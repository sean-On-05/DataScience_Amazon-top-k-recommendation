"""Blend two Kaggle top-20 submissions with weighted reciprocal ranks."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def read_submission(path):
    result = {}
    with path.open(newline="") as source:
        rows = csv.DictReader(source)
        if rows.fieldnames != ["user_id", "item_id"]:
            raise ValueError(f"Unexpected header in {path}")
        for row in rows:
            user = int(row["user_id"])
            items = tuple(map(int, row["item_id"].split()))
            if user in result or len(items) != 20 or len(set(items)) != 20:
                raise ValueError(f"Invalid recommendations for user {user} in {path}")
            result[user] = items
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bigmodel", "time_position", "sample", "train", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()

    reference = read_submission(args.sample)
    primary = read_submission(args.bigmodel)
    secondary = read_submission(args.time_position)
    if primary.keys() != reference.keys() or secondary.keys() != reference.keys():
        raise ValueError("Submission user IDs differ from the sample")

    catalog = set()
    seen = defaultdict(set)
    with args.train.open(newline="") as source:
        for row in csv.DictReader(source):
            user, item = int(row["user_id"]), int(row["item_id"])
            catalog.add(item)
            seen[user].add(item)

    shared = added = changed = 0
    temporary = args.output.with_suffix(".tmp")
    with temporary.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("user_id", "item_id"))
        for user in reference:
            base = primary[user]
            other = secondary[user]
            base_set = set(base)
            shared += len(base_set.intersection(other))

            scores = defaultdict(float)
            for weight, ranked in ((.7, base), (.3, other)):
                for rank, item in enumerate(ranked, 1):
                    if item in catalog and item not in seen[user]:
                        scores[item] += weight / (10 + rank)
            top = sorted(scores, key=lambda item: (-scores[item], item))[:20]
            if len(top) != 20:
                raise ValueError(f"Fewer than 20 valid items for user {user}")
            novel = len(set(top) - base_set)
            added += novel
            changed += bool(novel)
            writer.writerow((user, " ".join(map(str, top))))
    result = read_submission(temporary)
    if list(result) != list(reference) or len(result) != 36_043:
        raise ValueError("Unexpected output user count or order")
    if any(set(items) - catalog or seen[user].intersection(items) for user, items in result.items()):
        raise ValueError("Output contains out-of-catalog or previously reviewed items")
    temporary.replace(args.output)
    print(f"users={len(result)} mean_overlap={shared / len(result):.4f} "
          f"membership_changed={changed} replacements={added}")


if __name__ == "__main__":
    main()
