"""Build and validate the hybrid latent Kaggle submission."""

import csv

import numpy as np

from hybrid_latent_retrieval import NEGATIVES, expanded_features
from item_cf import read_pairs
from order_rerank_submission import candidate_features, generate
from ordering import read_review_order
from pool_order_folds import rank_points
from time_position_submission import context, temporal
from wide_rerank import fit_reranker

def read_users(path):
    with path.open(newline="") as source:
        return [int(row["user_id"]) for row in csv.DictReader(source)]


def train_reranker(raw, shape, dates, train, validation, meta, reviews):
    x, _, items, offsets, _ = generate(train, validation, meta, reviews)
    pairs = read_pairs(validation / "validation_truth.csv")
    assert np.array_equal(np.unique(pairs[:, 0]), np.arange(shape[0]))
    truth = np.split(pairs[:, 1], np.flatnonzero(np.diff(pairs[:, 0])) + 1)
    state = context(validation / "validation_train.csv", shape, raw, dates)
    _, _, _, labels, _, features = expanded_features(x, items, offsets, truth, state, train, meta)
    rng = np.random.default_rng(2026)
    sample = np.r_[np.flatnonzero(labels), rng.choice(np.flatnonzero(~labels), NEGATIVES, replace=False)]
    model = fit_reranker(features(sample), labels[sample])
    print("Reranker fitted on seed 42 validation candidates.", flush=True)
    return model


def build_submission(data, validation, meta, reviews, output):
    train = data / "train.csv"
    raw = read_review_order(reviews)
    shape = tuple(int(n) + 1 for n in raw.max(axis=0))
    dates = temporal.load_dates(train)
    model = train_reranker(raw, shape, dates, train, validation, meta, reviews)
    users = read_users(data / "sample_submission.csv")
    assert len(users) == 36_043
    assert sorted(users) == sorted(read_users(data / "test.csv")) == list(range(shape[0]))
    item_blocks, feature_blocks = [], []
    offsets = [0]
    for count, (user, items, features) in enumerate(
        candidate_features(train, train, meta, sorted(users), reviews), 1,
    ):
        assert user == count - 1
        item_blocks.append(items.astype(np.int32))
        feature_blocks.append(features)
        offsets.append(offsets[-1] + len(items))
        if count % 8000 == 0:
            print(f"Generated base features for {count} users.", flush=True)
    items, x, offsets = np.concatenate(item_blocks), np.concatenate(feature_blocks), np.array(offsets)
    del item_blocks, feature_blocks
    state = context(train, shape, raw, dates)
    observed = state[0]
    catalog = set(observed.indices)
    products, lookup, latent, _, expanded_offsets, features = expanded_features(
        x, items, offsets, [np.empty(0, dtype=np.int32)] * shape[0], state, train, meta,
    )
    scores = np.empty(len(products), dtype=np.float64)
    for start in range(0, len(products), 400_000):
        indices = np.arange(start, min(start + 400_000, len(products)))
        scores[indices] = model.predict_proba(features(indices))[:, 1]
    partial = output.with_suffix(".tmp")
    with partial.open("w", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(("user_id", "item_id"))
        for user in users:
            start, stop = expanded_offsets[user:user+2]
            left, right = offsets[user:user+2]
            section = slice(start, stop)
            ids = products[section]
            original = lookup[section] >= 0
            prior = np.zeros(len(ids))
            prior[original] = rank_points(x[left:right, 4], items[left:right])
            blend = .75 * rank_points(scores[section], ids) + .125 * prior
            blend += .125 * rank_points(latent[section], ids)
            top = ids[np.lexsort((ids, -blend))[:20]]
            seen = observed.indices[observed.indptr[user]:observed.indptr[user + 1]]
            assert len(top) == len(set(top)) == 20 and set(top) <= catalog
            assert not np.isin(top, seen).any()
            writer.writerow((user, " ".join(map(str, top))))
    assert read_users(partial) == users
    partial.replace(output)
    print(f"Wrote {output} with {len(users)} validated users.", flush=True)
