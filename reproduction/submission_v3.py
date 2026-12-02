"""submission_v3_1_bagging.csv(0.07705), submission_v3_2_newfeatures.csv(0.07751),
submission_v3_3_bigmodel.csv(0.07760, 최종) 3개를 한 번에 생성 (자체 검증 생략).
실행: python submission_v3.py  (data/에 대회 파일)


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


def collect(seed):
    path = CACHE / f"seed{seed}.npz"
    if path.exists():
        with np.load(path) as c:
            return c["x"], c["y"]
    split = v2.make_split(TRAIN, seed, Path(f"outputs/seed{seed}"))
    truth = {}
    for u, i in read_pairs(split / "validation_truth.csv"):
        truth.setdefault(int(u), set()).add(int(i))
    users = np.array(sorted(truth))
    ctx = Context(interactions_from(split / "validation_train.csv", shape))
    rng = np.random.default_rng(seed)
    xs, ys, t0 = [], [], time.time()
    for k, (user, items, x) in enumerate(v2.candidate_features(
            TRAIN, split / "validation_train.csv", users, REVIEWS, catalog, F, True), 1):
        y = np.isin(items, list(truth[user]))
        keep = y | (rng.random(len(y)) < 0.06)        # 양성 전부 + 음성 6%만 저장
        if keep.any():
            xs.append(np.hstack((x[keep], ctx.features(user, items[keep]))))
            ys.append(y[keep])
        if k % 6000 == 0:
            print(f"  시드 {seed}: {k}/{len(users)} ({time.time() - t0:.0f}초)", flush=True)
    x, y = np.concatenate(xs), np.concatenate(ys)
    np.savez(path, x=x, y=y)
    print(f"시드 {seed}: {len(y)}행, 양성 {y.sum()}", flush=True)
    return x, y


def big_model(x, y):
    return HistGradientBoostingClassifier(
        max_iter=500, max_leaf_nodes=31, learning_rate=0.04, min_samples_leaf=100,
        l2_regularization=2, early_stopping=False, random_state=2026).fit(x, y)


VARIANTS = {   # 이름: (사용 열, 모델 함수)
    "outputs/submission_v3_1_bagging.csv": (np.arange(V2_COLS), fit_reranker),
    "outputs/submission_v3_2_newfeatures.csv": (np.arange(V2_COLS + len(NEW_FIELDS)), fit_reranker),
    "outputs/submission_v3_3_bigmodel.csv": (np.arange(V2_COLS + len(NEW_FIELDS)), big_model),
}
models = {name: [] for name in VARIANTS}
for seed in SEEDS:
    x, y = collect(seed)
    rng = np.random.default_rng(2026 + seed)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    rows = np.concatenate((pos, rng.choice(neg, size=min(len(neg), 650000), replace=False)))
    for name, (cols, fit_fn) in VARIANTS.items():
        t0 = time.time()
        models[name].append(fit_fn(x[rows][:, cols], y[rows]))
        print(f"  학습 {name} 시드 {seed} ({time.time() - t0:.0f}초)", flush=True)
    del x, y

# ---- 전체 train으로 후보·특징 생성 → 3개 파일 동시 작성
test_users = np.array([int(r["user_id"]) for r in csv.DictReader(open(DATA / "sample_submission.csv"))])
ctx = Context(interactions_from(TRAIN, shape))
outs = {name: open(name, "w", newline="") for name in VARIANTS}
writers = {name: csv.writer(f) for name, f in outs.items()}
for w in writers.values():
    w.writerow(["user_id", "item_id"])
buffer, t0 = [], time.time()


def flush(buffer):
    x = np.concatenate([b[2] for b in buffer])
    offsets = np.cumsum([0] + [len(b[1]) for b in buffer])
    for name, (cols, _) in VARIANTS.items():
        score = np.mean([m.predict_proba(x[:, cols])[:, 1] for m in models[name]], axis=0)
        for (user, items, _), a, b in zip(buffer, offsets[:-1], offsets[1:]):
            final = 0.75 * v2.rank_points(score[a:b], items) + 0.25 * v2.rank_points(x[a:b, v2.BLEND_COLUMN], items)
            writers[name].writerow([user, " ".join(map(str, items[np.lexsort((items, -final))[:20]]))])


for k, (user, items, x) in enumerate(v2.candidate_features(TRAIN, TRAIN, test_users, REVIEWS, catalog, F, True), 1):
    buffer.append((user, items, np.hstack((x, ctx.features(user, items)))))
    if len(buffer) == 512:
        flush(buffer); buffer = []
    if k % 6000 == 0:
        print(f"  제출 후보 {k}/{len(test_users)} ({time.time() - t0:.0f}초)", flush=True)
if buffer:
    flush(buffer)
for f in outs.values():
    f.close()
print("완료", flush=True)
