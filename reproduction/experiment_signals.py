"""보고서 표 3과 4.3절의 신호 실험 (공통 검증셋 시드 42, 분모 59,036). Kaggle Notebook 셀 5~11을 스크립트로 묶은 것.

단계 5: 공통 준비 · 단계 6: EASE λ 500/1000/2000/4000 (최고 500, 0.048089)
단계 7: EASE + 메타데이터, 비중 0.3/1.0/3.0 (최고 1.0, 0.054543)
단계 8: GF-CF, alpha × k 격자 (최고 alpha 0.3, k 128, 0.049986)
단계 9: 저장 순서 점수 단독, 실제 순서 0.012840 vs 무작위 순서 0.000796
단계 10: 결합 점수 격자 (EASE+메타 1, GF-CF 1.0, 순서 0.5 → 0.060336; GF-CF 0.4만 0.056372, 순서 0.2만 0.057355)
단계 11: 최근 기록 가중 (0.054543 → 0.052815, 하락)
실행: python experiment_signals.py   (메모리 약 6GB)
"""
# %% 단계 5
# [공통 준비 - 새로 추가] 검증 분할(outputs/)을 불러와 행렬·정답·평가 함수를 만든다.
# 이후 셀들은 모두 이 셀의 변수(Xv, truth, val_users)와 함수(evaluate_many, norm01, fit_ease 등)를 사용한다.
# 먼저 python run.py split --seed 42 로 outputs/seed42/ 분할을 만든다.
import gc, json, time
from pathlib import Path
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
from item_cf import read_pairs, TOP_K
from ease import fit_ease, interactions_from
from ordering import read_review_order, first_seen_order, nearby_users

full_pairs = read_pairs(Path("data/train.csv"))
SHAPE = tuple(int(v) + 1 for v in full_pairs.max(axis=0))
N_USERS, N_ITEMS = SHAPE
Xv = interactions_from(Path("outputs/seed42/validation_train.csv"), SHAPE)   # 검증용 학습 행렬 (90%)
truth = {}
for u, i in read_pairs(Path("outputs/seed42/validation_truth.csv")):
    truth.setdefault(int(u), set()).add(int(i))
val_users = np.array(sorted(truth))
DENOM = sum(min(len(v), TOP_K) for v in truth.values())
BATCH = 512
print("검증 유저", len(val_users), "/ 분모", DENOM)


def seen_index(X, users):
    """users의 이미 본 상품 위치 (행 번호, 상품 번호)"""
    H = X[users]
    return np.repeat(np.arange(len(users)), np.diff(H.indptr)), H.indices


def norm01(S, seen, empty):
    """유저별 0~1 정규화: 본 상품·없는 상품은 0, 음수는 0, 행 최댓값으로 나눔"""
    S = np.maximum(np.asarray(S, dtype=np.float32), 0)
    S[seen] = 0
    S[:, empty] = 0
    S /= np.maximum(S.max(axis=1, keepdims=True), 1e-12)
    return S


def top20(S, seen, empty):
    """본 상품·없는 상품을 제외하고 점수 상위 20개 상품 ID (높은 순)"""
    S = np.array(S, dtype=np.float32)
    S[seen] = -np.inf
    S[:, empty] = -np.inf
    idx = np.argpartition(-S, TOP_K, axis=1)[:, :TOP_K]
    order = np.argsort(-np.take_along_axis(S, idx, 1), axis=1, kind="stable")
    return np.take_along_axis(idx, order, 1)


def evaluate_many(make_scores, X=None, users=None):
    """make_scores(batch_users, seen, empty) -> {설정이름: 점수행렬}. 모든 설정을 한 번에 Recall@20으로 평가"""
    X = Xv if X is None else X
    users = val_users if users is None else users
    empty = np.asarray(X.sum(axis=0)).ravel() == 0
    hits, t0 = {}, time.time()
    for s in range(0, len(users), BATCH):
        u = users[s:s + BATCH]
        seen = seen_index(X, u)
        if (s // BATCH) % 10 == 0:
            print(f"  진행 {s}/{len(users)} ({time.time() - t0:.0f}초)", flush=True)
        for name, S in make_scores(u, seen, empty).items():
            rec = top20(S, seen, empty)
            hits[name] = hits.get(name, 0) + sum(len(truth[int(x)].intersection(r.tolist())) for x, r in zip(u, rec))
    for name, h in sorted(hits.items(), key=lambda kv: -kv[1]):
        print(f"{name}: {h}/{DENOM} = {h / DENOM:.6f}")
    print(f"({time.time() - t0:.0f}초)")
    return hits

# %% 단계 6
# [EASE λ 확장 - 기존 셀 3 대체] λ를 500~4000까지 비교하고, 검증 최고 λ의 가중치 B를 메모리에 남긴다.
# 기존 셀 3(ease.py)과 달리 노트북 안에서 학습해서, 뒤 셀의 메타데이터·앙상블 실험에 그대로 재사용한다.
ease_hits = {}
B_ease, LAM = None, None
for lam in [500, 1000, 2000, 4000]:
    B = fit_ease(Xv, lam)
    h = evaluate_many(lambda u, seen, empty: {f"EASE λ={lam}": Xv[u] @ B})[f"EASE λ={lam}"]
    ease_hits[lam] = h
    if LAM is None or h > ease_hits[LAM]:
        B_ease, LAM = B, lam
    else:
        del B
    gc.collect()
print("선택한 λ =", LAM)

# %% 단계 7
# [EASE + 메타데이터 - 새로 추가] 브랜드(store)와 카테고리 경로를 '가상 유저' 행으로 붙여 EASE를 학습한다.
# 같은 브랜드·카테고리 상품끼리 가중치가 생겨 리뷰가 적은 상품을 보완. 메타 비중 w를 탐색하고 더 좋으면 B_ease를 교체한다.
def item_features(meta_path, n_items, min_items=2):
    """상품×특징 0/1 행렬. 특징 = store, 카테고리 경로 접두어(예: Women>Shoes>Boots)"""
    tokens = {}
    for line in open(meta_path, encoding="utf-8"):
        d = json.loads(line)
        toks = [f"store:{d['store']}"] if d.get("store") else []
        cats = [c for c in (d.get("categories") or []) if c != "Clothing, Shoes & Jewelry"]
        toks += ["cat:" + ">".join(cats[:j]) for j in range(1, len(cats) + 1)]
        tokens[int(d["item_id"])] = toks
    count = {}
    for toks in tokens.values():
        for t in toks:
            count[t] = count.get(t, 0) + 1
    vocab = {t: k for k, t in enumerate(t for t, c in count.items() if c >= min_items)}  # 상품 1개짜리 특징은 버림
    rows, cols = zip(*[(i, vocab[t]) for i, toks in tokens.items() for t in toks if t in vocab])
    return sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n_items, len(vocab)))

F = item_features("data/item_meta.jsonl", N_ITEMS)
print("메타 특징 수:", F.shape[1])
META_W = 0.0                       # 0이면 메타 미사용 (셀 6의 EASE 그대로)
best_h = ease_hits[LAM]
for w in [0.3, 1.0, 3.0]:
    B = fit_ease(sp.vstack([Xv, w * F.T]).tocsr(), LAM)    # 추천 점수는 실제 유저 행으로만 계산
    h = evaluate_many(lambda u, seen, empty: {f"EASE+메타 w={w}": Xv[u] @ B})[f"EASE+메타 w={w}"]
    if h > best_h:
        B_ease, META_W, best_h = B, w, h
    else:
        del B
    gc.collect()
print(f"선택: λ={LAM}, 메타 비중 w={META_W} (적중 {best_h})")

# %% 단계 8
# [GF-CF 그래프 필터 - 새로 추가] 정규화한 상품-상품 행렬(선형 필터) + SVD 저주파 성분(이상적 필터)으로 점수 계산.
# 학습이 필요 없고, 간접 연결(A-B-C)까지 반영해 EASE와 다른 관점의 점수를 준다. alpha와 k를 한 번에 탐색.
def gfcf_parts(X, k_max):
    du = np.asarray(X.sum(axis=1)).ravel()
    di = np.asarray(X.sum(axis=0)).ravel()
    Di = (1 / np.sqrt(np.maximum(di, 1))).astype(np.float32)
    R = (sp.diags(1 / np.sqrt(np.maximum(du, 1))) @ X @ sp.diags(Di)).astype(np.float32).tocsr()
    P = (R.T @ R).toarray()                         # 선형 필터 (상품×상품 밀집)
    _, _, vt = svds(R, k=k_max)                     # svds는 특잇값 오름차순 → 뒤집어서 큰 순으로
    return P, Di, np.ascontiguousarray(vt[::-1], dtype=np.float32)

def gfcf_score(X, u, P, Di, vt, alpha, k):
    Xb = X[u]
    low = (Xb.multiply(Di).tocsr() @ vt[:k].T) @ vt[:k]   # 저주파(이상적 필터) 성분
    return Xb @ P + alpha * low / Di

K_LIST, A_LIST = [128, 256], [0.1, 0.3, 1.0]
t0 = time.time()
P_g, Di_g, vt_g = gfcf_parts(Xv, max(K_LIST))
print(f"GF-CF 준비 {time.time() - t0:.0f}초")
def gfcf_grid(u, seen, empty):
    Xb = Xv[u]
    lin = Xb @ P_g                                        # 선형 필터 부분은 배치당 한 번만 계산
    Z = Xb.multiply(Di_g).tocsr() @ vt_g.T                # 저주파 성분의 공통 부분도 한 번만
    out = {}
    for k in K_LIST:
        low = (Z[:, :k] @ vt_g[:k]) / Di_g
        for a in A_LIST:
            out[(a, k)] = lin + a * low
    return out

g_hits = evaluate_many(gfcf_grid)
G_ALPHA, G_K = max(g_hits, key=g_hits.get)
print(f"선택: alpha={G_ALPHA}, k={G_K}")

# %% 단계 9
# [저장 순서 점수 - 새로 추가] train_reviews.jsonl 순서에서 앞뒤 이웃 유저의 상품을 점수화한다 (ordering.py 함수 재사용).
# 검증 정답은 순서 계산에서 제외. 실제 순서와 무작위 순서를 단독 모델로 비교해 신호가 진짜인지 확인한다.
order_pairs = read_review_order(Path("data/train_reviews.jsonl"))
WINDOW = 30                         # 앞뒤 이웃 수 (보고서 표 3의 저장 순서 이웃과 같은 설정)

def order_parts(X, window, shuffle=False):
    order = first_seen_order(order_pairs, X)
    if shuffle:
        order = np.random.default_rng(42).permutation(order)
    inv_pop = (1 / np.sqrt(np.maximum(np.asarray(X.sum(axis=0)).ravel(), 1))).astype(np.float32)
    return nearby_users(order, N_USERS, window), inv_pop

def order_score(X, u, N, inv_pop):
    return (N[u] @ X).toarray() * inv_pop

N_v, inv_v = order_parts(Xv, WINDOW)
N_s, _ = order_parts(Xv, WINDOW, shuffle=True)
evaluate_many(lambda u, seen, empty: {
    "순서 점수 단독 (실제 순서)": order_score(Xv, u, N_v, inv_v),
    "순서 점수 단독 (무작위 순서)": order_score(Xv, u, N_s, inv_v)})
del N_s; gc.collect()

# %% 단계 10
# [앙상블 가중치 탐색 - 새로 추가] EASE(+메타), GF-CF, 순서 점수를 유저별 0~1 정규화 후 가중합.
# EASE 비중을 1로 고정하고 GF-CF·순서 비중을 격자 탐색한다. 모든 조합을 데이터 한 번 훑을 때 같이 평가.
WG_LIST = [0, 0.2, 0.4, 0.7, 1.0]
WO_LIST = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]

def blend_grid(u, seen, empty):
    e = norm01(Xv[u] @ B_ease, seen, empty)
    g = norm01(gfcf_score(Xv, u, P_g, Di_g, vt_g, G_ALPHA, G_K), seen, empty)
    o = norm01(order_score(Xv, u, N_v, inv_v), seen, empty)
    return {(wg, wo): e + wg * g + wo * o for wg in WG_LIST for wo in WO_LIST}

blend_hits = evaluate_many(blend_grid)
W_G, W_O = max(blend_hits, key=blend_hits.get)
print(f"선택: GF-CF 비중 {W_G}, 순서 비중 {W_O} (EASE 1 고정)")

# %% 단계 11
# [최근 기록 가중 - 선택 실험] 유저 기록 중 최근 상품일수록 큰 가중치(0.5~1)를 줘서 EASE 점수를 계산한다.
# 검증셋이 랜덤 분할이라 로컬에서는 효과가 작게 보일 수 있음. 여기서 효과가 크지 않으면 생략해도 된다.
import csv
ts = {}
with open("data/train.csv") as f:
    for r in csv.DictReader(f):
        ts[(int(r["user_id"]), int(r["item_id"]))] = int(r["timestamp"])

def recency_weighted(X):
    X = X.tocsr().copy()
    for u in range(X.shape[0]):
        a, b = X.indptr[u], X.indptr[u + 1]
        if b - a > 1:
            t = np.array([ts[(u, int(i))] for i in X.indices[a:b]])
            rank = t.argsort().argsort() / (b - a - 1)       # 0(가장 오래됨) ~ 1(가장 최근)
            X.data[a:b] = 0.5 + 0.5 * rank
    return X

Xv_rec = recency_weighted(Xv)
evaluate_many(lambda u, seen, empty: {"EASE (기록 균등)": Xv[u] @ B_ease,
                                      "EASE (최근 기록 가중)": Xv_rec[u] @ B_ease})

