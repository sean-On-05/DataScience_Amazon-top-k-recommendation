"""보고서 1.2절(인기 편중)과 1.4절·표 2(리뷰 파일 저장 순서)의 분석 수치.

1) 리뷰 파일 구조: 유저 블록 연속 여부, 블록 안 행 순서(최신순), ID와 파일 위치의 순위 상관
2) 인접 유저가 상품을 하나 이상 공유하는 비율: 리뷰 파일 순서 vs user_id 순서(train.csv) vs 무작위 쌍
3) 표 2: 공통 검증셋(시드 42)에서 이웃이 연속으로 가진 상품의 정답 비율 (양쪽 / 한쪽, 바로 옆 1명)
4) 1.2절: 인기 상품 15779와 인기 2~5위·50위 상품의 정답 비율
실행: python run.py split --seed 42  →  python ordering_artifact_analysis.py
"""
import argparse
import collections
import csv
import json
import random
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def read_sets(path):
    sets = collections.defaultdict(set)
    with path.open() as source:
        for row in csv.DictReader(source):
            sets[int(row["user_id"])].add(int(row["item_id"]))
    return sets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--split", type=Path, default=Path("outputs/seed42"))
    args = parser.parse_args()

    rows = []
    with (args.data / "train_reviews.jsonl").open(encoding="utf-8") as source:
        for line in source:
            d = json.loads(line)
            rows.append((int(d["user_id"]), int(d["item_id"])))
    stamp = {}
    with (args.data / "train.csv").open() as source:
        for r in csv.DictReader(source):
            stamp[int(r["user_id"]), int(r["item_id"])] = int(r["timestamp"])

    # 1) 파일 구조
    order, runs, first_item = [], collections.Counter(), {}
    previous = None
    for position, (u, i) in enumerate(rows):
        if u != previous:
            runs[u] += 1
            if runs[u] == 1:
                order.append(u)
        previous = u
        first_item.setdefault(i, position)
    blocks = sum(1 for u in order if runs[u] == 1)
    same_user = [(a, b) for a, b in zip(rows, rows[1:]) if a[0] == b[0]]
    newest_first = sum(stamp[b] <= stamp[a] for a, b in same_user) / len(same_user)
    first_user = {u: k for k, u in enumerate(order)}
    users = sorted(first_user)
    items = sorted(first_item)
    print(f"유저 {len(order)}명 중 리뷰가 한 덩어리로 연속된 유저 {blocks}명")
    print(f"같은 유저 안에서 다음 행이 같거나 더 오래된 비율 {newest_first:.3f} (최신순 저장)")
    print(f"순위 상관: user_id vs 첫 등장 위치 {spearmanr(users, [first_user[u] for u in users])[0]:.4f}, "
          f"item_id vs 첫 등장 위치 {spearmanr(items, [first_item[i] for i in items])[0]:.4f}")

    # 2) 인접 유저 공유 비율
    full = collections.defaultdict(set)
    for u, i in rows:
        full[u].add(i)

    def share(pairs):
        return sum(1 for a, b in pairs if full[a] & full[b]) / len(pairs)

    by_id = sorted(order)
    rng = random.Random(0)
    print(f"인접 유저 공유 비율: 리뷰 파일 순서 {share(list(zip(order, order[1:]))):.3f}, "
          f"user_id 순서 {share(list(zip(by_id, by_id[1:]))):.3f}, "
          f"무작위 쌍 {share([tuple(rng.sample(order, 2)) for _ in range(len(order) - 1)]):.3f}")

    # 3) 표 2: 연속 구간별 정답 비율 (검증 분할 기준, 숨긴 기록은 이웃 판단에서 제외)
    fit = read_sets(args.split / "validation_train.csv")
    truth = read_sets(args.split / "validation_truth.csv")
    n = len(order)

    def run(p, item, step):
        k, q = 0, p + step
        while 0 <= q < n and item in fit[order[q]]:
            k, q = k + 1, q + step
        return k

    counts, hits = collections.Counter(), collections.Counter()
    single_cand = single_hit = 0
    for p, u in enumerate(order):
        neighbors = set()
        if p > 0:
            neighbors |= fit[order[p - 1]]
        if p < n - 1:
            neighbors |= fit[order[p + 1]]
        for item in neighbors - fit[u]:
            left, right = run(p, item, -1), run(p, item, 1)
            if left + right == 1:
                single_cand += 1
                single_hit += item in truth[u]
            key = ("양쪽" if left and right else "한쪽", min(left + right, 10))
            counts[key] += 1
            hits[key] += item in truth[u]
    print(f"바로 옆 1명만 보유: 후보 {single_cand}, 정답 비율 {single_hit / single_cand:.4f}")
    for key in sorted(counts):
        print(f"{key[0]} 연속 {key[1]}{'+' if key[1] == 10 else ''}명: 후보 {counts[key]}, 정답 비율 {hits[key] / counts[key]:.3f}")

    # 4) 인기 편중
    frequency = collections.Counter(i for s in fit.values() for i in s)
    ranked = [i for i, _ in frequency.most_common(50)]
    den = sum(min(20, len(v)) for v in truth.values())

    def precision(item):
        eligible = [u for u in truth if item not in fit[u]]
        return sum(item in truth[u] for u in eligible) / len(eligible)

    print(f"상품 15779 정답 비율 {precision(15779):.4f}, 인기 2~5위 "
          f"{[round(precision(i), 4) for i in ranked[1:5]]}, 50위 {precision(ranked[-1]):.4f}")
    print(f"추천 한 칸의 평균 정답 비율(Recall 0.078 기준) {0.078 * den / (20 * len(truth)):.4f}")


if __name__ == "__main__":
    main()
