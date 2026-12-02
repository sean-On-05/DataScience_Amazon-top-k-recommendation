"""보고서 표 5의 3~4행. 저장 순서 기반 상품 유사도: 파일에서 거리 d 이내로 인접한 두 유저가 각각 가진 상품 쌍을 1/d 가중으로 세어
상품×상품 행렬 S를 만들고, 코사인 정규화 후 아이템 CF처럼 점수화한다.
평가: 공통 검증셋(시드 42) 전체 유저. 단독 / 무작위 순서 대조 / 기존 세 신호 결합(0.060336)에 추가."""
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import order_rerank_v2 as v2
from ease import interactions_from
from item_cf import read_pairs, TOP_K
from ordering import first_seen_order, nearby_users, read_review_order

split = Path("outputs/seed42")   # python run.py split --seed 42 로 생성
shape = tuple(int(n) + 1 for n in read_pairs(Path("data/train.csv")).max(axis=0))
Xv = interactions_from(split / "validation_train.csv", shape)
truth = {}
for u, i in read_pairs(split / "validation_truth.csv"):
    truth.setdefault(int(u), set()).add(int(i))
users = np.array(sorted(truth))
DEN = sum(min(len(v), TOP_K) for v in truth.values())
empty = np.asarray(Xv.sum(axis=0)).ravel() == 0
freq = np.asarray(Xv.sum(axis=0)).ravel()
order = first_seen_order(read_review_order(Path("data/train_reviews.jsonl")), Xv)
shuffled = np.random.default_rng(42).permutation(order)


def order_similarity(order, windows):
    """windows 각각에 대한 정규화된 S 행렬 (누적 합)"""
    X = Xv[order].tocsr()
    S, out = None, {}
    for d in range(1, max(windows) + 1):
        A = (X[:-d].T @ X[d:]) * (1.0 / d)
        S = A + A.T if S is None else S + A + A.T
        if d in windows:
            M = S.tocoo()
            data = M.data / np.sqrt(np.maximum(freq[M.row], 1) * np.maximum(freq[M.col], 1))
            M = sp.csr_matrix((data.astype(np.float32), (M.row, M.col)), shape=S.shape)
            M.setdiag(0); M.eliminate_zeros()
            out[d] = M
            print(f"  창 {d}: 비영 원소 {M.nnz:,}", flush=True)
    return out


t0 = time.time()
sims = order_similarity(order, (1, 3, 10))
sims_shuffled = order_similarity(shuffled, (10,))
print(f"유사도 행렬 준비 {time.time() - t0:.0f}초", flush=True)

# 기존 세 신호 (EASE+메타, GF-CF, 순서 이웃) — 지난 검증 최고 결합 0.060336
F = v2.item_features(Path("data/item_meta.jsonl"), shape[1])
B, P, Di, vt = v2.extra_models(Xv, F)
N = nearby_users(order, shape[0], 30)
inv_pop = (1 / np.sqrt(np.maximum(freq, 1))).astype(np.float32)
print(f"기존 모델 준비 {time.time() - t0:.0f}초", flush=True)


def norm(S, seen):
    S = np.maximum(np.asarray(S, dtype=np.float32), 0)
    S[seen] = 0; S[:, empty] = 0
    return S / np.maximum(S.max(axis=1, keepdims=True), 1e-12)


def top20(S, seen):
    S = np.array(S, dtype=np.float32); S[seen] = -np.inf; S[:, empty] = -np.inf
    idx = np.argpartition(-S, TOP_K, axis=1)[:, :TOP_K]
    return idx


hits = {}
W_LIST = [0.1, 0.25, 0.5, 1.0]
for s in range(0, len(users), 512):
    u = users[s:s + 512]
    H = Xv[u]
    seen = (np.repeat(np.arange(len(u)), np.diff(H.indptr)), H.indices)
    raw = {f"단독 창{d}": (H @ M).toarray() for d, M in sims.items()}
    raw["단독 창10 (무작위 순서)"] = (H @ sims_shuffled[10]).toarray()
    configs = dict(raw)
    low = (H.multiply(Di).tocsr() @ vt.T) @ vt
    base = (norm(H @ B, seen) + v2.BLEND_GF * norm((H @ P).toarray() + v2.GF_ALPHA * low / Di, seen)
            + v2.BLEND_ORDER * norm((N[u] @ Xv).toarray() * inv_pop, seen))
    configs["기존 결합 (기준)"] = base
    for d in sims:
        n_s = norm(raw[f"단독 창{d}"], seen)
        for w in W_LIST:
            configs[f"기존 결합 + 순서유사도 창{d} ×{w}"] = base + w * n_s
    n_s = norm(raw["단독 창10 (무작위 순서)"], seen)
    for w in W_LIST:
        configs[f"기존 결합 + 무작위 순서 창10 ×{w}"] = base + w * n_s
    for name, S in configs.items():
        rec = top20(S, seen)
        hits[name] = hits.get(name, 0) + sum(len(truth[int(x)].intersection(r.tolist())) for x, r in zip(u, rec))
    if (s // 512) % 10 == 0:
        print(f"  {s}/{len(users)} ({time.time() - t0:.0f}초)", flush=True)

print(f"\n분모 {DEN}")
for name, h in sorted(hits.items(), key=lambda kv: -kv[1]):
    print(f"{name}: {h}/{DEN} = {h / DEN:.6f}")
