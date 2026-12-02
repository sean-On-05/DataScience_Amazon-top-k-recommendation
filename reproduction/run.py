"""Reproduce submission CSVs and order-reranking validation results."""
import argparse
import csv
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
from random import Random


def histories(path):
    result = defaultdict(set)
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            result[int(row["user_id"])].add(int(row["item_id"]))
    return result


def write_split(train, folder, seed):
    folder.mkdir(parents=True, exist_ok=True)
    rng = Random(seed)
    with (folder / "validation_train.csv").open("w", newline="") as fit, (
        folder / "validation_truth.csv"
    ).open("w", newline="") as truth:
        fit_writer, truth_writer = csv.writer(fit), csv.writer(truth)
        for writer in (fit_writer, truth_writer):
            writer.writerow(("user_id", "item_id"))
        for user, items in sorted(histories(train).items()):
            count = min(len(items) - 1, max(1, (len(items) + 5) // 10))
            held = set(rng.sample(sorted(items), count))
            fit_writer.writerows((user, item) for item in sorted(items - held))
            truth_writer.writerows((user, item) for item in sorted(held))


def read_users(path):
    with path.open(newline="") as source:
        return [int(row["user_id"]) for row in csv.DictReader(source)]


def write_popularity(data, output):
    by_user = histories(data / "train.csv")
    counts = Counter(item for items in by_user.values() for item in items)
    ranking = sorted(counts, key=lambda item: (-counts[item], item))
    users = read_users(data / "sample_submission.csv")
    if len(set(users)) != len(users) or sorted(users) != sorted(read_users(data / "test.csv")):
        raise ValueError("Sample and test users must match")
    with output.open("w", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(("user_id", "item_id"))
        for user in users:
            top = list(islice((item for item in ranking if item not in by_user[user]), 20))
            if len(top) != 20:
                raise ValueError(f"Fewer than 20 available items for user {user}")
            writer.writerow((user, " ".join(map(str, top))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("split", "popularity", "order-eval", "time-position", "hybrid-latent"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    parser.add_argument("--meta", type=Path)
    parser.add_argument("--reviews", type=Path)
    args = parser.parse_args()
    train = args.data / "train.csv"
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "popularity":
        write_popularity(args.data, args.out / "submission.csv")
        return
    seed = args.seed if args.command in ("split", "order-eval") else 42
    validation = args.out / f"seed{seed}"
    write_split(train, validation, seed)
    if args.command == "split":
        return
    meta = args.meta or args.data / "item_meta.jsonl"
    if args.meta is None and not meta.is_file():
        meta = args.data / "item_meta.zip"
    reviews = args.reviews or args.data / "train_reviews.jsonl"
    if args.command == "order-eval":
        from ordering_rerank_local import evaluate, generate

        evaluate(*generate(train, validation, meta, reviews))
    elif args.command == "time-position":
        from time_position_submission import build_submission

        build_submission(args.data, validation, meta, reviews, args.out / "time_position_submission.csv")
    else:
        from hybrid_latent_submission import build_submission

        build_submission(args.data, validation, meta, reviews, args.out / "hybrid_latent_submission.csv")


if __name__ == "__main__":
    main()
