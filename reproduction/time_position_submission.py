"""Build a Kaggle CSV using the validated activity-period and position features."""
import csv
from itertools import islice

import numpy as np

import active_period_rerank as temporal
from ease import interactions_from
from item_cf import read_pairs
from order_rerank_submission import candidate_features, generate
from ordering import first_seen_order, read_review_order
from pool_order_folds import rank_points
from time_position_rerank import extra_features
from wide_rerank import fit_reranker


def context(path, shape, raw, dates):
    fit = interactions_from(path, shape)
    sequence = first_seen_order(raw, fit)
    periods = temporal.periods(path, dates, *shape)
    return fit, sequence, periods


def extend(features, indices, offsets, items, state):
    fit, sequence, periods = state
    return np.column_stack((
        features, extra_features(indices, offsets, items, fit, sequence),
        temporal.extra_features(indices, offsets, items, *periods),
    ))


def build_submission(data, validation, meta, reviews, output):
    train = data / "train.csv"
    raw = read_review_order(reviews)
    shape = tuple(int(n) + 1 for n in raw.max(axis=0))
    dates = temporal.load_dates(train)
    features, labels, items, offsets, _ = generate(train, validation, meta, reviews)
    rng = np.random.default_rng(2026)
    chosen = np.r_[np.flatnonzero(labels), rng.choice(np.flatnonzero(~labels), 650000, replace=False)]
    state = context(validation / "validation_train.csv", shape, raw, dates)
    model = fit_reranker(extend(features[chosen, :25], chosen, offsets, items, state), labels[chosen])
    del features, labels, items, offsets, state
    print("Reranker fitted on seed 42 validation candidates.", flush=True)

    def get_users(name):
        with (data / name).open(newline="") as source:
            return [int(row["user_id"]) for row in csv.DictReader(source)]
    users = get_users("sample_submission.csv")
    assert len(set(users)) == len(users) and sorted(users) == sorted(get_users("test.csv"))
    assert sorted(users) == list(range(shape[0]))
    state = context(train, shape, raw, dates)
    interactions = state[0]
    catalog = set(read_pairs(train)[:, 1])
    partial = output.with_suffix(".tmp")
    stream = candidate_features(train, train, meta, users, reviews)
    count = 0
    with partial.open("w", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(("user_id", "item_id"))
        while batch := list(islice(stream, 2048)):
            batch_users, product_lists, feature_lists = zip(*batch)
            offsets = np.r_[0, np.cumsum(np.bincount(batch_users, weights=[len(p) for p in product_lists],
                                                     minlength=shape[0]).astype(np.int64))]
            # Candidate feature rows must follow ascending user ID for the offset mapping.
            sequence = np.argsort(batch_users)
            items = np.concatenate([product_lists[index] for index in sequence])
            features = np.concatenate([feature_lists[index] for index in sequence])
            values = extend(features, np.arange(len(items)), offsets, items, state)
            probabilities = model.predict_proba(values)[:, 1]
            for user in batch_users:
                left, right = offsets[user:user + 2]
                ranking = items[left:right]
                score = .75 * rank_points(probabilities[left:right], ranking)
                score += .25 * rank_points(features[left:right, 4], ranking)
                top = ranking[np.lexsort((ranking, -score))[:20]]
                seen = interactions.indices[interactions.indptr[user]:interactions.indptr[user + 1]]
                assert len(set(top)) == 20 and set(top) <= catalog and not np.isin(top, seen).any()
                assert user == users[count]
                writer.writerow((user, " ".join(map(str, top))))
                count += 1
            print(f"Ranked {count} users.", flush=True)
    assert count == len(users) == 36043
    partial.replace(output)
    print(f"Wrote {output}", flush=True)
