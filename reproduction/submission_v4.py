"""submission_v4_lambdamart_ensemble.csv 생성 (Kaggle 0.07712, 자체 검증 생략).
LambdaMART(직접 구현) 순위 50% + submission_v3.py의 bigmodel 분류기 순위 50%를 합친 뒤 결합 점수와 75:25로 섞는다.
먼저 submission_v3.py를 실행해 cache_v3/seed42~44.npz가 있어야 한다.
실행: python submission_v4.py
기존 run_v3.py의 특징 50개를 그대로 사용.

파일 1: v2 특징 34개, 검증 분할 3개(시드 42·43·44)로 학습한 모델 3개 평균 + 결합 점수 25%
파일 2: 파일 1 + 새 특징 16개 (시간 겹침 5, 메타데이터 3, 유저 취향 비율 3, 순서 연속 구간 5)
파일 3: 파일 2 + 모델 용량 확대 (반복 500회, 학습률 0.04, 잎 31개)
"""
import csv
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

import order_rerank_v2 as v2
from ease import interactions_from
from item_cf import read_pairs
from order_rerank_submission import catalog_features
from ordering import first_seen_order, read_review_order
from wide_rerank import fit_reranker

DATA = Path("data"); TRAIN = DATA / "train.csv"; REVIEWS = DATA / "train_reviews.jsonl"; META = DATA / "item_meta.jsonl"
CACHE = Path("cache_v3"); CACHE.mkdir(exist_ok=True); Path("outputs").mkdir(exist_ok=True)
SEEDS = (42, 43, 44)
DAY = 86_400_000
BIG = 2_000_000_000_000
V2_COLS = 34
NEW_FIELDS = ("time_overlap", "time_active", "time_median_gap", "time_window_count", "time_window_share",
              "rating_number", "average_rating", "price", "leaf_share", "cat2_share", "store_share",
              "run_left", "run_right", "run_both", "nearest_owner", "owners_within3")

shape = tuple(int(n) + 1 for n in read_pairs(TRAIN).max(axis=0))
N_USERS, N_ITEMS = shape
U_ALL, I_ALL, T_ALL = [], [], []
with TRAIN.open() as f:
    for r in csv.DictReader(f):
        U_ALL.append(int(r["user_id"])); I_ALL.append(int(r["item_id"])); T_ALL.append(int(r["timestamp"]))
U_ALL, I_ALL, T_ALL = np.array(U_ALL), np.array(I_ALL), np.array(T_ALL, dtype=np.int64)

# ---- 메타데이터 (상품별 고정값)
rating_number = np.zeros(N_ITEMS, np.float32); average_rating = np.zeros(N_ITEMS, np.float32)
price = np.full(N_ITEMS, -1, np.float32)
leaf_code = np.full(N_ITEMS, -1); cat2_code = np.full(N_ITEMS, -1); store_code = np.full(N_ITEMS, -1)
codes = {"leaf": {}, "cat2": {}, "store": {}}
with META.open(encoding="utf-8") as f:
    for d in map(json.loads, f):
        i = int(d["item_id"])
        rating_number[i] = float(d.get("rating_number") or 0)
        average_rating[i] = float(d.get("average_rating") or 0)
        try:
            price[i] = float(str(d.get("price")).replace("$", "").replace(",", ""))
        except (TypeError, ValueError):
            pass
        cats = [c for c in (d.get("categories") or []) if isinstance(c, str)]
        if len(cats) > 2:
            leaf_code[i] = codes["leaf"].setdefault(cats[-1].casefold(), len(codes["leaf"]))
        if len(cats) >= 3:
            cat2_code[i] = codes["cat2"].setdefault(">".join(cats[1:3]), len(codes["cat2"]))
        store = str(d.get("store") or "").strip().casefold()
        if store:
            store_code[i] = codes["store"].setdefault(store, len(codes["store"]))
price = np.nan_to_num(price, nan=-1)
ORDER_PAIRS = read_review_order(REVIEWS)


class Context:
    """한 학습 행렬(검증 분할 또는 전체 train)에서 보이는 기록만으로 새 특징 16개를 계산"""

    def __init__(self, fit):
        self.fit = fit
        visible = np.asarray(fit[U_ALL, I_ALL]).ravel() > 0
        u, i, t = U_ALL[visible], I_ALL[visible], T_ALL[visible]
        self.keys = np.sort(i.astype(np.int64) * BIG + t)            # 상품별 리뷰 시각 (정렬)
        order = np.lexsort((t, i)); i_s, t_s = i[order], t[order]
        ptr = np.searchsorted(i_s, np.arange(N_ITEMS + 1))
        self.i_count = np.diff(ptr)
        has = self.i_count > 0
        self.i_first = np.where(has, t_s[np.minimum(ptr[:-1], len(t_s) - 1)], 0)
        self.i_last = np.where(has, t_s[np.maximum(ptr[1:] - 1, 0)], 0)
        self.i_med = np.where(has, t_s[np.clip((ptr[:-1] + ptr[1:] - 1) // 2, 0, len(t_s) - 1)], 0)
        order = np.lexsort((t, u)); u_s, t_s = u[order], t[order]
        ptr = np.searchsorted(u_s, np.arange(N_USERS + 1))
        self.u_first = t_s[np.minimum(ptr[:-1], len(t_s) - 1)]
        self.u_last = t_s[np.maximum(ptr[1:] - 1, 0)]
        self.u_med = t_s[np.clip((ptr[:-1] + ptr[1:] - 1) // 2, 0, len(t_s) - 1)]
        self.order = first_seen_order(ORDER_PAIRS, fit)
        self.pos = np.full(N_USERS, -1); self.pos[self.order] = np.arange(len(self.order))

    def history(self, user):
        return self.fit.indices[self.fit.indptr[user]:self.fit.indptr[user + 1]]

    def features(self, user, items):
        h = self.history(user)
        uf, ul, um = self.u_first[user], self.u_last[user], self.u_med[user]
        has = self.i_count[items] > 0
        span = max(ul - uf, DAY)
        overlap = np.clip(np.minimum(ul, self.i_last[items]) - np.maximum(uf, self.i_first[items]), 0, None) / span * has
        active = has & (self.i_first[items] <= ul) & (self.i_last[items] >= uf)
        med_gap = np.where(has, np.log1p(np.abs(um - self.i_med[items]) / DAY), 10.0)
        base = items.astype(np.int64) * BIG
        window = (np.searchsorted(self.keys, base + ul + 30 * DAY, "right")
                  - np.searchsorted(self.keys, base + uf - 30 * DAY, "left"))
        share = window / np.maximum(self.i_count[items], 1)

        def same_share(code):
            c = code[items]
            return ((c[:, None] == code[h][None, :]) & (c[:, None] >= 0)).sum(axis=1) / len(h)

        presence = np.zeros((2, 30, len(items)), bool)
        p, n = self.pos[user], len(self.order)
        for side, step in enumerate((-1, 1)):
            for d in range(1, 31):
                q = p + step * d
                if 0 <= q < n:
                    presence[side, d - 1] = np.isin(items, self.history(self.order[q]))
        run_left = np.cumprod(presence[0], axis=0).sum(axis=0)
        run_right = np.cumprod(presence[1], axis=0).sum(axis=0)
        anywhere = presence.any(axis=0)
        nearest = np.where(anywhere.any(axis=0), anywhere.argmax(axis=0) + 1, 31)
        within3 = presence[:, :3].sum(axis=(0, 1))
        return np.column_stack((
            overlap, active, med_gap, np.log1p(window), share,
            np.log1p(rating_number[items]), average_rating[items], price[items],
            same_share(leaf_code), same_share(cat2_code), same_share(store_code),
            run_left, run_right, (run_left > 0) & (run_right > 0), nearest, within3,
        )).astype(np.float32)


catalog = catalog_features(N_ITEMS, META)
F = v2.item_features(META, N_ITEMS)
print("준비 완료", flush=True)



def collect_groups(seed, max_neg=50):
    """LambdaMART용: 후보에 정답이 하나라도 있는 유저만, 양성 전부 + 음성 최대 50개를 유저 단위 묶음으로 저장"""
    path = CACHE / f"groups{seed}.npz"
    if path.exists():
        with np.load(path) as c:
            return c["x"], c["y"], c["g"]
    split = v2.make_split(TRAIN, seed, Path(f"outputs/seed{seed}"))
    truth = {}
    for u, i in read_pairs(split / "validation_truth.csv"):
        truth.setdefault(int(u), set()).add(int(i))
    users = np.array(sorted(truth))
    ctx = Context(interactions_from(split / "validation_train.csv", shape))
    rng = np.random.default_rng(100 + seed)
    xs, ys, gs, t0 = [], [], [], time.time()
    for k, (user, items, x) in enumerate(v2.candidate_features(
            TRAIN, split / "validation_train.csv", users, REVIEWS, catalog, F, True), 1):
        y = np.isin(items, list(truth[user]))
        if y.any():
            neg = np.flatnonzero(~y)
            keep = np.sort(np.concatenate((np.flatnonzero(y), rng.choice(neg, min(len(neg), max_neg), replace=False))))
            xs.append(np.hstack((x[keep], ctx.features(user, items[keep])))); ys.append(y[keep]); gs.append(len(keep))
        if k % 6000 == 0:
            print(f"  시드 {seed}: {k}/{len(users)} ({time.time() - t0:.0f}초)", flush=True)
    x, y, g = np.concatenate(xs), np.concatenate(ys), np.array(gs)
    np.savez(path, x=x, y=y, g=g)
    print(f"시드 {seed}: 유저 묶음 {len(g)}개, {len(y)}행, 양성 {y.sum()}", flush=True)
    return x, y, g


def lambdamart(x, y, groups, n_trees=200, lr=0.1, leaves=31, min_leaf=200, holdout=0.1):
    """LambdaRank 기울기(쌍별 NDCG 변화량 × 로지스틱 가중)를 회귀 트리로 반복 학습. 묶음 10%로 학습 상태만 확인"""
    from sklearn.ensemble import HistGradientBoostingRegressor
    n_g = len(groups)
    gid = np.repeat(np.arange(n_g), groups)
    start = np.r_[0, np.cumsum(groups)[:-1]]
    pi, pj = [], []
    for s, n in zip(start, groups):
        lab = y[s:s + n]
        p, q = s + np.flatnonzero(lab), s + np.flatnonzero(~lab)
        pi.append(np.repeat(p, len(q))); pj.append(np.tile(q, len(p)))
    pi, pj = np.concatenate(pi), np.concatenate(pj)
    npos = np.bincount(gid, y.astype(float), n_g).astype(int)
    idcg = np.array([np.sum(1 / np.log2(2 + np.arange(k))) for k in npos])
    check = np.random.default_rng(0).random(n_g) < holdout          # 학습 상태 확인용 묶음
    train_pair = ~check[gid[pi]]
    score = np.zeros(len(y))
    trees = []

    def recall20():
        order = np.lexsort((-score, gid))
        rank = np.empty(len(y), int); rank[order] = np.arange(len(y)) - start[gid[order]]
        hit = (rank < 20) & y & check[gid]
        return hit.sum() / np.minimum(npos[check], 20).sum()

    print(f"LambdaMART: 묶음 {n_g}개, 쌍 {len(pi):,}개, 시작 Recall@20(확인 묶음) {recall20():.4f}", flush=True)
    for t in range(1, n_trees + 1):
        order = np.lexsort((-score, gid))
        rank = np.empty(len(y), int); rank[order] = np.arange(len(y)) - start[gid[order]] + 1
        disc = 1 / np.log2(1 + rank)
        rho = 1 / (1 + np.exp(np.clip(score[pi] - score[pj], -30, 30)))
        lam = rho * np.abs(disc[pi] - disc[pj]) / idcg[gid[pi]] * train_pair
        grad = np.bincount(pi, lam, len(y)) - np.bincount(pj, lam, len(y))
        rows = ~check[gid]
        tree = HistGradientBoostingRegressor(max_iter=1, learning_rate=1.0, max_leaf_nodes=leaves,
                                             min_samples_leaf=min_leaf, early_stopping=False, random_state=t)
        tree.fit(x[rows], grad[rows])
        score += lr * tree.predict(x)
        trees.append(tree)
        if t % 25 == 0:
            print(f"  트리 {t}: 확인 묶음 Recall@20 {recall20():.4f}", flush=True)
    return trees


def big_model(x, y):
    return HistGradientBoostingClassifier(
        max_iter=500, max_leaf_nodes=31, learning_rate=0.04, min_samples_leaf=100,
        l2_regularization=2, early_stopping=False, random_state=2026).fit(x, y)


# ---- 1) 기존 bigmodel 분류기 (cache_v3의 표본 재사용)
classifiers = []
for seed in SEEDS:
    with np.load(CACHE / f"seed{seed}.npz") as c:
        x, y = c["x"], c["y"]
    rng = np.random.default_rng(2026 + seed)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    rows = np.concatenate((pos, rng.choice(neg, size=min(len(neg), 650000), replace=False)))
    classifiers.append(big_model(x[rows], y[rows]))
    print(f"분류기 시드 {seed} 학습 완료", flush=True)
    del x, y

# ---- 2) LambdaMART (시드 3개의 유저 묶음을 합쳐 하나의 모델)
parts = [collect_groups(s) for s in SEEDS]
xg = np.concatenate([p[0] for p in parts]); yg = np.concatenate([p[1] for p in parts]); gg = np.concatenate([p[2] for p in parts])
del parts
trees = lambdamart(xg, yg, gg)
del xg, yg, gg

# ---- 3) 전체 train 후보에 적용해 제출 파일 1개 작성
OUT = "outputs/submission_v4_lambdamart_ensemble.csv"
test_users = np.array([int(r["user_id"]) for r in csv.DictReader(open(DATA / "sample_submission.csv"))])
ctx = Context(interactions_from(TRAIN, shape))
f = open(OUT, "w", newline=""); writer = csv.writer(f); writer.writerow(["user_id", "item_id"])
buffer, t0 = [], time.time()


def flush(buffer):
    x = np.concatenate([b[2] for b in buffer])
    offsets = np.cumsum([0] + [len(b[1]) for b in buffer])
    cls = np.mean([m.predict_proba(x)[:, 1] for m in classifiers], axis=0)
    lm = np.sum([t.predict(x) for t in trees], axis=0)
    for (user, items, _), a, b in zip(buffer, offsets[:-1], offsets[1:]):
        ranker = 0.5 * v2.rank_points(lm[a:b], items) + 0.5 * v2.rank_points(cls[a:b], items)
        final = 0.75 * v2.rank_points(ranker, items) + 0.25 * v2.rank_points(x[a:b, v2.BLEND_COLUMN], items)
        writer.writerow([user, " ".join(map(str, items[np.lexsort((items, -final))[:20]]))])


for k, (user, items, x) in enumerate(v2.candidate_features(TRAIN, TRAIN, test_users, REVIEWS, catalog, F, True), 1):
    buffer.append((user, items, np.hstack((x, ctx.features(user, items)))))
    if len(buffer) == 512:
        flush(buffer); buffer = []
    if k % 6000 == 0:
        print(f"  제출 후보 {k}/{len(test_users)} ({time.time() - t0:.0f}초)", flush=True)
if buffer:
    flush(buffer)
f.close()
print("완료", flush=True)
