"""저장 순서 재정렬 v2: order_rerank_submission.py에 네 가지 개선을 더한 버전.

(1) EASE+메타데이터, GF-CF(저주파 포함), 세 신호 결합 점수의 상위 100개를 후보에 추가하고
    각 모델의 원점수·정규화 점수·순위를 특징으로 추가 (--no-extra로 끄면 기존 파이프라인과 동일)
(2) 시드가 다른 검증 분할 여러 개로 학습 데이터를 늘리고, 분할별 모델의 예측을 평균(배깅)
(3) LightGBM lambdarank 모델 옵션 (유저별 순위를 직접 최적화, lightgbm이 설치된 경우만)
(4) 최종 결합 방식 비교: 재정렬 단독 / +기존 rrf3 25% / +결합 점수 25%

평가는 팀 기존 방식과 같다: 시드 42 분할의 유저를 rng(2026)으로 75:25로 나눠 25%(9,011명)에서만 채점.
다른 시드 분할로 학습할 때도 이 평가 유저는 학습에서 제외한다.
"""

import argparse
import csv
import json
import time
from pathlib import Path
from random import Random

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

from ease import fit_ease, interactions_from
from ensemble import paired_candidates
from item_cf import read_pairs
from lexical_candidates import best_indices, user_candidates
from order_rerank_submission import catalog_features, graph_rows
from ordering import first_seen_order, nearby_users, read_review_order
from wide_rerank import fit_reranker

BASE_COLUMNS = 25          # 기존 order_rerank 특징 수 (기존 22개 + 순서 3개). 4번 열이 rrf3
NEW_FIELDS = ("ease_meta", "gfcf", "blend", "ease_meta_norm", "gfcf_norm",
              "ease_meta_rank", "gfcf_rank", "blend_rank", "new_candidate")
BLEND_COLUMN = BASE_COLUMNS + 2
EASE_LAMBDA, META_WEIGHT = 500, 1.0              # 검증 최고: EASE+메타 0.054543
GF_ALPHA, GF_K = 0.3, 128                        # 검증 최고: GF-CF 0.049986
BLEND_GF, BLEND_ORDER = 1.0, 0.5                 # 검증 최고: 결합 0.060336


# ---------------------------------------------------------------- 검증 분할
def make_split(train_path, seed, outdir):
    """popularity.py와 똑같은 규칙(유저별 (n+5)//10개, 최소 1개는 학습에 남김)으로 시드만 바꿔 분할"""
    if (outdir / "validation_truth.csv").exists():
        return outdir
    outdir.mkdir(parents=True, exist_ok=True)
    histories = {}
    with train_path.open() as source:
        for row in csv.DictReader(source):
            histories.setdefault(int(row["user_id"]), set()).add(int(row["item_id"]))
    rng = Random(seed)
    fit, truth = {}, {}
    for user, items in sorted(histories.items()):
        size = min(len(items) - 1, max(1, (len(items) + 5) // 10))
        held = set(rng.sample(sorted(items), size))
        fit[user] = items - held
        if held:
            truth[user] = held
    for name, data in (("validation_train", fit), ("validation_truth", truth)):
        with (outdir / f"{name}.csv").open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["user_id", "item_id"])
            writer.writerows((u, i) for u, items in data.items() for i in sorted(items))
    return outdir


# ---------------------------------------------------------------- (1) 추가 모델
def item_features(meta_path, n_items, min_items=2):
    """상품×특징 0/1 행렬. 특징 = store, 카테고리 경로 접두어(예: Women>Shoes>Boots)"""
    tokens = {}
    with Path(meta_path).open(encoding="utf-8") as source:
        for line in source:
            d = json.loads(line)
            toks = [f"store:{d['store']}"] if d.get("store") else []
            cats = [c for c in (d.get("categories") or []) if c != "Clothing, Shoes & Jewelry"]
            toks += ["cat:" + ">".join(cats[:j]) for j in range(1, len(cats) + 1)]
            tokens[int(d["item_id"])] = toks
    count = {}
    for toks in tokens.values():
        for t in toks:
            count[t] = count.get(t, 0) + 1
    vocab = {t: k for k, t in enumerate(t for t, c in count.items() if c >= min_items)}
    rows, cols = zip(*[(i, vocab[t]) for i, toks in tokens.items() for t in toks if t in vocab])
    return sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n_items, len(vocab)))


def extra_models(fit, features):
    """EASE+메타 가중치 B, GF-CF의 선형 필터 P·정규화 벡터 Di·저주파 기저 vt"""
    weights = fit_ease(sp.vstack([fit, META_WEIGHT * features.T]).tocsr(), EASE_LAMBDA)
    du = np.asarray(fit.sum(axis=1)).ravel()
    di = np.asarray(fit.sum(axis=0)).ravel()
    inv_item = (1 / np.sqrt(np.maximum(di, 1))).astype(np.float32)
    scaled = (sp.diags(1 / np.sqrt(np.maximum(du, 1))) @ fit @ sp.diags(inv_item)).astype(np.float32).tocsr()
    linear = (scaled.T @ scaled).tocsr()      # 대부분 0이라 희소 행렬로 저장 (밀집이면 1.5GB)
    _, _, vt = svds(scaled, k=GF_K)
    return weights, linear, inv_item, np.ascontiguousarray(vt[::-1], dtype=np.float32)


def extra_rows(fit, users, models):
    """유저마다 (EASE+메타 점수 행, GF-CF 점수 행)을 128명씩 묶어 계산해 하나씩 내보냄"""
    weights, linear, inv_item, vt = models
    for start in range(0, len(users), 128):
        histories = fit[users[start:start + 128]]
        ease_meta = np.asarray(histories @ weights)
        low = (histories.multiply(inv_item).tocsr() @ vt.T) @ vt
        gfcf = (histories @ linear).toarray() + GF_ALPHA * low / inv_item
        yield from zip(ease_meta, gfcf)


def norm_row(row, history, empty):
    x = np.maximum(row, 0).astype(np.float32)
    x[history] = 0
    x[empty] = 0
    peak = x.max()
    return x / peak if peak > 0 else x


def top_items(row, history, empty, k=100):
    x = np.array(row, dtype=np.float64)
    x[history] = -np.inf
    x[empty] = -np.inf
    top = best_indices(x, k)
    return top[np.isfinite(x[top])]


# ---------------------------------------------------------------- 후보·특징 생성
def candidate_features(full_path, split_path, users, reviews, catalog, meta_features, extra):
    """order_rerank_submission.candidate_features와 같은 25개 특징 + (extra일 때) 새 후보와 9개 특징"""
    shape = tuple(int(n) + 1 for n in read_pairs(full_path).max(axis=0))
    fit = interactions_from(split_path, shape)
    co = (fit.T @ fit).tocsr()
    frequency = fit.getnnz(axis=0)
    empty = frequency == 0
    retained = set(map(tuple, read_pairs(split_path)))
    ratings = {}
    with full_path.open() as source:
        for row in csv.DictReader(source):
            key = int(row["user_id"]), int(row["item_id"])
            if key in retained:
                ratings[key] = float(row["rating"]), float(row["timestamp"])
    del retained
    text, neighbors, sims, stores, leaves = catalog
    ordered = first_seen_order(read_review_order(reviews), fit)
    if len(ordered) < len(users):
        raise ValueError("Review order did not cover all users.")
    proximity = nearby_users(ordered, shape[0], 30)
    popularity_correction = 1 / np.sqrt(np.maximum(frequency, 1))

    def proximity_scores():
        for start in range(0, len(users), 128):
            yield from (proximity[users[start:start + 128]] @ fit).toarray() * popularity_correction

    if extra:
        models = extra_models(fit, meta_features)
        extras = extra_rows(fit, users, models)
    else:
        extras = ((None, None) for _ in users)
    print("Candidate sources ready.", flush=True)

    for (user, ease, cf), turbo, order_scores, (ease_meta, gfcf) in zip(
        paired_candidates(split_path, users, shape), graph_rows(fit, users),
        proximity_scores(), extras, strict=True,
    ):
        left, right = fit.indptr[user:user + 2]
        history = fit.indices[left:right]
        title = user_candidates(history, neighbors, sims, shape[1])
        order_scores[history] = 0
        order_candidates = best_indices(order_scores, 100)
        order_candidates = order_candidates[order_scores[order_candidates] > 0]
        old_sources = np.concatenate((ease, cf, title, turbo))
        sources = [old_sources, order_candidates]
        if extra:
            ease_meta_norm = norm_row(ease_meta, history, empty)
            gfcf_norm = norm_row(gfcf, history, empty)
            blend = (ease_meta_norm + BLEND_GF * gfcf_norm
                     + BLEND_ORDER * norm_row(order_scores, history, empty))
            ranked_new = [top_items(s, history, empty) for s in (ease_meta, gfcf, blend)]
            sources += ranked_new
        items = np.unique(np.concatenate(sources))

        # ---- 아래는 기존 order_rerank_submission.py와 동일한 25개 특징
        order_rank = np.zeros(len(items), dtype=np.float32)
        order_rank[np.searchsorted(items, order_candidates)] = 1 / (21 + np.arange(len(order_candidates)))
        old_candidate = np.isin(items, old_sources)
        reciprocal = np.zeros((len(items), 4), dtype=np.float32)
        for col, ranked in enumerate((ease, cf, title, turbo)):
            reciprocal[np.searchsorted(items, ranked), col] = 1 / (21 + np.arange(len(ranked)))
        rrf3 = reciprocal[:, :3].mean(axis=1)
        rrf4 = 0.9 * rrf3 + 0.1 * reciprocal[:, 3]
        title_sim = (text[items] @ text[history].T).toarray() * 0.5
        nearest = title_sim.argmax(axis=1)
        title_max = title_sim[np.arange(len(items)), nearest]
        second = np.partition(title_sim, -2, axis=1)[:, -2] if len(history) > 1 else title_max
        joint = co[items][:, history].toarray()
        review = np.array([ratings[user, item] for item in history])
        age = (review[:, 1].max() - review[:, 1]) / 86_400_000
        same_store = (stores[items, None] == stores[history]) & (stores[items, None] != "")
        same_leaf = (leaves[items, None] == leaves[history]) & (leaves[items, None] != "")
        blocks = [
            reciprocal, rrf3, rrf4, np.log1p(frequency[items]), np.full(len(items), len(history)),
            title_max, title_sim.mean(axis=1), second, joint.max(axis=1),
            joint.sum(axis=1), (joint > 0).sum(axis=1), (joint >= 5).sum(axis=1),
            same_store.sum(axis=1), same_leaf.sum(axis=1),
            same_store[np.arange(len(items)), nearest], same_leaf[np.arange(len(items)), nearest],
            review[nearest, 0], np.log1p(age[nearest]),
            (joint @ review[:, 0]) / np.maximum(joint.sum(axis=1), 1),
            order_rank, order_scores[items], old_candidate,
        ]
        # ---- (1) 새 특징 9개
        if extra:
            def reciprocal_rank(top):
                r = np.zeros(len(items), dtype=np.float32)
                r[np.searchsorted(items, top)] = 1 / (21 + np.arange(len(top)))
                return r
            prior = np.concatenate((old_sources, order_candidates))
            blocks += [
                ease_meta[items], gfcf[items], blend[items], ease_meta_norm[items], gfcf_norm[items],
                *(reciprocal_rank(top) for top in ranked_new), ~np.isin(items, prior),
            ]
        yield user, items, np.column_stack(blocks).astype(np.float32)


def generate(full_path, split_dir, reviews, catalog, meta_features, extra):
    truth = {}
    for user, item in read_pairs(split_dir / "validation_truth.csv"):
        truth.setdefault(int(user), set()).add(int(item))
    users = np.array(sorted(truth))
    features, labels, items, offsets = [], [], [], [0]
    t0 = time.time()
    for user, cand, values in candidate_features(full_path, split_dir / "validation_train.csv", users,
                                                  reviews, catalog, meta_features, extra):
        features.append(values)
        labels.append(np.isin(cand, list(truth[user])))
        items.append(cand.astype(np.int32))
        offsets.append(offsets[-1] + len(cand))
        if len(offsets) % 4000 == 0:
            print(f"  features for {len(offsets) - 1}/{len(users)} users ({time.time() - t0:.0f}s)", flush=True)
    return dict(features=np.concatenate(features), labels=np.concatenate(labels),
                items=np.concatenate(items), offsets=np.array(offsets), users=users,
                denominators=np.array([min(20, len(truth[u])) for u in users]))


def load_or_generate(args, seed, catalog, meta_features):
    path = args.cache / f"seed{seed}_{'extra' if args.extra else 'base'}.npz"
    if path.exists():
        print(f"Loading cached features {path}", flush=True)
        with np.load(path) as cache:
            return {k: cache[k] for k in cache.files}
    split_dir = make_split(args.data / "train.csv", seed, Path("outputs") / f"seed{seed}")   # run.py split과 같은 분할
    data = generate(args.data / "train.csv", split_dir, args.reviews, catalog, meta_features, args.extra)
    args.cache.mkdir(parents=True, exist_ok=True)
    np.savez(path, **data)
    print(f"Saved {path}: {len(data['labels'])} rows, {data['labels'].sum()} positives", flush=True)
    return data


# ---------------------------------------------------------------- (2)(3) 모델 학습
def rows_of(data, user_indices):
    return np.concatenate([np.arange(data["offsets"][u], data["offsets"][u + 1]) for u in user_indices])


def sample_rows(rows, labels, rng):
    """팀 기존 방식: 양성 전부 + 음성 최대 65만 개 무작위"""
    positives = rows[labels[rows]]
    negatives = rows[~labels[rows]]
    negatives = rng.choice(negatives, size=min(len(negatives), 650000), replace=False)
    return np.concatenate((positives, negatives))


def fit_lambdarank(datasets, excluded_users, seed=2026):
    """유저별로 정답이 하나라도 있는 후보 목록만 사용, 음성은 유저당 최대 150개"""
    import lightgbm as lgb
    rng = np.random.default_rng(seed)
    xs, ys, groups = [], [], []
    for data in datasets.values():
        for k, user in enumerate(data["users"]):
            if user in excluded_users:
                continue
            a, b = data["offsets"][k], data["offsets"][k + 1]
            label = data["labels"][a:b]
            if not label.any():
                continue
            index = np.arange(a, b)
            negatives = index[~label]
            if len(negatives) > 150:
                negatives = rng.choice(negatives, 150, replace=False)
            keep = np.sort(np.concatenate((index[label], negatives)))
            xs.append(data["features"][keep])
            ys.append(data["labels"][keep].astype(np.int32))
            groups.append(len(keep))
    model = lgb.LGBMRanker(
        objective="lambdarank", n_estimators=400, learning_rate=0.05, num_leaves=31,
        min_child_samples=100, reg_lambda=2.0, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, random_state=seed, verbose=-1,
    )
    model.fit(np.concatenate(xs), np.concatenate(ys), group=groups)
    return model


def rank_points(score, candidates):
    order = np.lexsort((candidates, -score))
    points = np.empty(len(order))
    points[order] = 1 / (21 + np.arange(len(order)))
    return points


# ---------------------------------------------------------------- 평가
def evaluate(datasets, extra, use_lgbm):
    base = datasets[42]
    n = len(base["denominators"])
    rng = np.random.default_rng(2026)
    learn_idx, eval_idx = np.array_split(rng.permutation(n), [int(n * 0.75)])
    eval_users = set(base["users"][eval_idx].tolist())
    eval_idx = np.sort(eval_idx)
    eval_rows = rows_of(base, eval_idx)
    x = base["features"][eval_rows]
    total = int(base["denominators"][eval_idx].sum())
    all_columns = np.arange(base["features"].shape[1])

    # 시드 42: 팀 wide_rerank.evaluate와 같은 순서로 음성 샘플링 → 기존 결과 재현용
    selected42 = sample_rows(rows_of(base, learn_idx), base["labels"], rng)
    scores = {}
    model = fit_reranker(base["features"][selected42][:, :BASE_COLUMNS], base["labels"][selected42])
    scores["A 기존 25개 특징 (시드42)"] = model.predict_proba(x[:, :BASE_COLUMNS])[:, 1]
    if extra:
        model = fit_reranker(base["features"][selected42], base["labels"][selected42])
        probabilities = [model.predict_proba(x)[:, 1]]
        scores["B 전체 특징 (시드42)"] = probabilities[0]
        print("Trained B.", flush=True)
    if len(datasets) > 1:
        if not extra:
            probabilities = [scores["A 기존 25개 특징 (시드42)"]]
        columns = all_columns if extra else np.arange(BASE_COLUMNS)
        for seed, data in datasets.items():
            if seed == 42:
                continue
            keep = np.flatnonzero(~np.isin(data["users"], list(eval_users)))
            selected = sample_rows(rows_of(data, keep), data["labels"], rng)
            model = fit_reranker(data["features"][selected][:, columns], data["labels"][selected])
            probabilities.append(model.predict_proba(x[:, columns])[:, 1])
            print(f"Trained bagging member seed {seed}.", flush=True)
        scores[f"C 배깅 (시드 {len(datasets)}개 평균)"] = np.mean(probabilities, axis=0)
    if use_lgbm:
        try:
            ranker = fit_lambdarank(datasets, eval_users)
            scores["D LambdaRank (전체 시드)"] = ranker.predict(x)
            print("Trained D.", flush=True)
        except ImportError:
            print("lightgbm이 없어 LambdaRank는 건너뜀", flush=True)

    fusions = {"단독": None, "+rrf3 25%": 4}
    if extra:
        fusions["+결합점수 25%"] = BLEND_COLUMN
    hits = {(name, f): 0 for name in scores for f in fusions}
    coverage, pointer = 0, 0
    for u in eval_idx:
        a, b = base["offsets"][u], base["offsets"][u + 1]
        section = slice(pointer, pointer + b - a)
        pointer = section.stop
        candidates, targets = base["items"][a:b], base["labels"][a:b]
        coverage += min(20, int(targets.sum()))
        for name, score in scores.items():
            model_points = rank_points(score[section], candidates)
            for fusion, column in fusions.items():
                final = model_points if column is None else (
                    0.75 * model_points + 0.25 * rank_points(x[section, column], candidates))
                hits[name, fusion] += int(targets[np.lexsort((candidates, -final))[:20]].sum())
    print(f"\n평가 유저 {len(eval_idx)}명, 분모 {total}, 후보 상한 {coverage / total:.6f}")
    for (name, fusion), count in sorted(hits.items(), key=lambda kv: -kv[1]):
        print(f"{name} | {fusion}: {count}/{total} = {count / total:.6f}")


# ---------------------------------------------------------------- 제출
def write_submission(args, datasets, catalog, meta_features):
    columns = np.arange(datasets[42]["features"].shape[1])
    rng = np.random.default_rng(2026)
    if args.model == "lgbm":
        models = [fit_lambdarank(datasets, set())]
        predict = lambda m, v: m.predict(v)
    else:
        models = []
        for seed, data in datasets.items():
            selected = sample_rows(np.arange(len(data["labels"])), data["labels"], rng)
            models.append(fit_reranker(data["features"][selected][:, columns], data["labels"][selected]))
        predict = lambda m, v: m.predict_proba(v)[:, 1]
    datasets.clear()
    print(f"Trained {len(models)} model(s) for submission.", flush=True)

    fusion_column = {"none": None, "rrf3": 4, "blend": BLEND_COLUMN}[args.fusion]
    with (args.data / "sample_submission.csv").open(newline="") as source:
        users = np.array([int(row["user_id"]) for row in csv.DictReader(source)])
    with (args.data / "test.csv").open(newline="") as source:
        test = [int(row["user_id"]) for row in csv.DictReader(source)]
    if sorted(users.tolist()) != sorted(test) or len(set(users.tolist())) != len(users):
        raise ValueError("Sample submission and test user lists differ.")
    train = args.data / "train.csv"
    args.submission.parent.mkdir(parents=True, exist_ok=True)
    with args.submission.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["user_id", "item_id"])
        for index, (user, items, values) in enumerate(
            candidate_features(train, train, users, args.reviews, catalog, meta_features, args.extra), 1
        ):
            score = np.mean([predict(m, values) for m in models], axis=0)
            final = rank_points(score, items)
            if fusion_column is not None:
                final = 0.75 * final + 0.25 * rank_points(values[:, fusion_column], items)
            top = items[np.lexsort((items, -final))[:20]]
            writer.writerow([user, " ".join(map(str, top))])
            if index % 8000 == 0:
                print(f"Ranked {index} submission users.", flush=True)
    print(f"Wrote {args.submission}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--meta", type=Path, default=Path("data/item_meta.jsonl"))
    parser.add_argument("--reviews", type=Path, default=Path("data/train_reviews.jsonl"))
    parser.add_argument("--cache", type=Path, default=Path("cache_v2"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--no-extra", dest="extra", action="store_false",
                        help="새 후보·특징 없이 기존 파이프라인 그대로 (재현 확인용)")
    parser.add_argument("--lgbm", action="store_true", help="평가에 LambdaRank 모델 포함")
    parser.add_argument("--submission", type=Path, help="지정하면 평가 대신 제출 파일 생성")
    parser.add_argument("--model", choices=("hgb", "lgbm"), default="hgb")
    parser.add_argument("--fusion", choices=("none", "rrf3", "blend"), default="rrf3")
    args = parser.parse_args()
    if 42 not in args.seeds:
        parser.error("평가 기준이 시드 42 분할이므로 --seeds에 42가 있어야 합니다.")

    shape = tuple(int(n) + 1 for n in read_pairs(args.data / "train.csv").max(axis=0))
    catalog = catalog_features(shape[1], args.meta)
    meta_features = item_features(args.meta, shape[1]) if args.extra else None
    print("Catalog features ready.", flush=True)
    datasets = {seed: load_or_generate(args, seed, catalog, meta_features) for seed in sorted(args.seeds)}
    if args.submission:
        write_submission(args, datasets, catalog, meta_features)
    else:
        evaluate(datasets, args.extra, args.lgbm)


if __name__ == "__main__":
    main()
