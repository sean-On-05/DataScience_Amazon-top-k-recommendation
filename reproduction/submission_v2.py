"""submission_order_rerank_v2.csv 생성 (Kaggle 0.07634).

order_rerank_v2의 후보·특징(34개)으로 시드 42 분할에서 재정렬 모델을 학습한다.
평가 유저 9,011명에서 기존 25개 특징(A)과 전체 특징(B), 결합 방식 3종을 비교해 최고 조합을 고르고
(로컬 최고: B + 결합 점수 25% = 0.078153), 그 조합으로 전체 train.csv에 대한 제출 파일을 만든다.
메모리를 줄이려고 음성 후보는 6%만 저장한다(평가 유저는 전체 후보 저장).
실행: python submission_v2.py  (data/에 대회 파일)
"""
import csv, time
from pathlib import Path
import numpy as np
import order_rerank_v2 as v2
from item_cf import read_pairs
from order_rerank_submission import catalog_features
from wide_rerank import fit_reranker

DATA = Path("data"); TRAIN = DATA / "train.csv"; REVIEWS = DATA / "train_reviews.jsonl"; META = DATA / "item_meta.jsonl"
shape = tuple(int(n) + 1 for n in read_pairs(TRAIN).max(axis=0))
catalog = catalog_features(shape[1], META)
F = v2.item_features(META, shape[1])
split = v2.make_split(TRAIN, 42, Path("outputs/seed42"))
truth = {}
for u, i in read_pairs(split / "validation_truth.csv"):
    truth.setdefault(int(u), set()).add(int(i))
users = np.array(sorted(truth))
n = len(users)
perm = np.random.default_rng(2026).permutation(n)
eval_users = set(users[perm[int(n * 0.75):]].tolist())          # 팀과 같은 평가 유저 9,011명
rng = np.random.default_rng(7)
S_x, S_y, S_eval = [], [], []
E = {"x": [], "y": [], "items": [], "off": [0], "den": []}
t0 = time.time()
for k, (user, items, x) in enumerate(v2.candidate_features(TRAIN, split / "validation_train.csv", users,
                                                            REVIEWS, catalog, F, True), 1):
    y = np.isin(items, list(truth[user]))
    keep = y | (rng.random(len(y)) < 0.06)
    S_x.append(x[keep]); S_y.append(y[keep]); S_eval.append(np.full(keep.sum(), user in eval_users))
    if user in eval_users:
        E["x"].append(x); E["y"].append(y); E["items"].append(items)
        E["off"].append(E["off"][-1] + len(items)); E["den"].append(min(20, len(truth[user])))
    if k % 4000 == 0:
        print(f"  검증 분할 후보 {k}/{n} ({time.time() - t0:.0f}초)", flush=True)
Sx, Sy, Se = np.concatenate(S_x), np.concatenate(S_y), np.concatenate(S_eval)
del S_x, S_y, S_eval
Ex, Ey, Ei = np.concatenate(E["x"]), np.concatenate(E["y"]), np.concatenate(E["items"])
off, total = np.array(E["off"]), int(sum(E["den"]))
del E
print(f"학습 표본 {len(Sy)}행 (양성 {Sy.sum()}), 평가 유저 {len(off) - 1}명 / 분모 {total}", flush=True)

def sample(mask, seed):
    r = np.random.default_rng(seed)
    pos = np.flatnonzero(mask & Sy); neg = np.flatnonzero(mask & ~Sy)
    neg = r.choice(neg, size=min(len(neg), 650000), replace=False)
    return np.concatenate((pos, neg))

learn = sample(~Se, 2026)
cols = {"A 기존 25개 특징": np.arange(v2.BASE_COLUMNS), "B 전체 특징": np.arange(Sx.shape[1])}
probs = {name: fit_reranker(Sx[learn][:, c], Sy[learn]).predict_proba(Ex[:, c])[:, 1] for name, c in cols.items()}
fusions = {"none": None, "rrf3": 4, "blend": v2.BLEND_COLUMN}
hits = {(m, f): 0 for m in probs for f in fusions}
cover = 0
for u in range(len(off) - 1):
    s = slice(off[u], off[u + 1]); cand, tgt = Ei[s], Ey[s]
    cover += min(20, int(tgt.sum()))
    for m, p in probs.items():
        pts = v2.rank_points(p[s], cand)
        for f, c in fusions.items():
            fin = pts if c is None else 0.75 * pts + 0.25 * v2.rank_points(Ex[s, c], cand)
            hits[m, f] += int(tgt[np.lexsort((cand, -fin))[:20]].sum())
print(f"\n후보 상한 {cover / total:.6f}")
for (m, f), h in sorted(hits.items(), key=lambda kv: -kv[1]):
    print(f"{m} | {f}: {h}/{total} = {h / total:.6f}", flush=True)
best_model, best_fusion = max(hits, key=hits.get)
print(f"선택: {best_model} | {best_fusion}", flush=True)
del Ex, Ey, Ei

# 제출: 선택한 조합을 전체 유저(평가 유저 포함) 표본으로 다시 학습 → 전체 train.csv 후보에 적용
c = cols[best_model]
rows_all = sample(np.ones(len(Sy), bool), 2026)
model = fit_reranker(Sx[rows_all][:, c], Sy[rows_all])
del Sx, Sy, Se
fc = fusions[best_fusion]
test_users = np.array([int(r["user_id"]) for r in csv.DictReader(open(DATA / "sample_submission.csv"))])
t0 = time.time()
Path("outputs").mkdir(exist_ok=True)
with open("outputs/submission_order_rerank_v2.csv", "w", newline="") as out:
    w = csv.writer(out); w.writerow(["user_id", "item_id"])
    for k, (user, items, x) in enumerate(v2.candidate_features(TRAIN, TRAIN, test_users, REVIEWS, catalog, F, True), 1):
        fin = v2.rank_points(model.predict_proba(x[:, c])[:, 1], items)
        if fc is not None:
            fin = 0.75 * fin + 0.25 * v2.rank_points(x[:, fc], items)
        w.writerow([user, " ".join(map(str, items[np.lexsort((items, -fin))[:20]]))])
        if k % 4000 == 0:
            print(f"  제출 후보 {k}/{len(test_users)} ({time.time() - t0:.0f}초)", flush=True)
print("완료: outputs/submission_order_rerank_v2.csv", flush=True)
