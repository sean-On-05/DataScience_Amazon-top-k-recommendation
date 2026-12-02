"""Retrieve additional candidates in a shared interaction and catalog embedding."""
import csv
import json

import numpy as np
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from order_rerank_submission import catalog_features, metadata_rows
from ordering import nearby_users
from time_position_submission import extend

NEGATIVES = 650_000


def latent_candidates(fit, existing, offsets, truth, metadata):
    titles = [""] * fit.shape[1]
    categories = [""] * fit.shape[1]
    with metadata_rows(metadata) as source:
        for record in map(json.loads, source):
            item = record["item_id"]
            titles[item] = record.get("title") or ""
            categories[item] = " ".join(
                "catalog_" + str(part).lower().replace(" ", "_")
                for part in (record.get("categories") or [])[1:]
            )
    words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, dtype=np.float32)
    text = words.fit_transform([f"{title} {category}" for title, category in zip(titles, categories)])
    users = np.maximum(fit.getnnz(axis=1), 1).astype(np.float32)
    interactions = normalize(fit.T.multiply(1 / np.sqrt(users)).tocsr())
    profiles = hstack((interactions, .8 * text), format="csr")
    embedding = normalize(TruncatedSVD(
        n_components=192, n_iter=5, random_state=2026,
    ).fit_transform(profiles))
    user_vectors = normalize(fit @ embedding)
    item_blocks, lookup_blocks, scores, labels = [], [], [], []
    new_offsets = [0]
    for start in range(0, fit.shape[0], 128):
        values = user_vectors[start:start+128] @ embedding.T
        for position, values_for_user in enumerate(values):
            user = start + position
            left, right = offsets[user:user+2]
            old = existing[left:right]
            if left == right:
                new_offsets.append(new_offsets[-1])
                continue
            familiar = fit.indices[fit.indptr[user]:fit.indptr[user+1]]
            old_scores = values_for_user[old]
            values_for_user[old] = -np.inf
            values_for_user[familiar] = -np.inf
            proposed = np.argpartition(-values_for_user, 49)[:50]
            proposed = proposed[np.lexsort((proposed, -values_for_user[proposed]))]
            proposed = proposed[np.isfinite(values_for_user[proposed])]
            items = np.r_[old, proposed].astype(np.int32)
            item_blocks.append(items)
            lookup_blocks.append(np.r_[np.arange(left, right, dtype=np.int32),
                                        np.full(len(proposed), -1, dtype=np.int32)])
            scores.append(np.r_[old_scores, values_for_user[proposed]])
            labels.append(np.isin(items, truth[user]))
            new_offsets.append(new_offsets[-1] + len(items))
    return (*(np.concatenate(blocks) for blocks in (item_blocks, lookup_blocks, scores, labels)),
            np.array(new_offsets))


def complete_novel_features(fit, order, products, lookup, offsets, train, metadata):
    text, _, _, stores, leaves = catalog_features(fit.shape[1], metadata)
    properties = {}
    with train.open() as source:
        for line in csv.DictReader(source):
            key = int(line["user_id"]), int(line["item_id"])
            properties[key] = float(line["rating"]), float(line["timestamp"])
    co = (fit.T @ fit).tocsr()
    near = nearby_users(order, fit.shape[0], 30)
    popularity = np.maximum(fit.getnnz(axis=0), 1)
    novel = np.flatnonzero(lookup < 0)
    result = np.zeros((len(novel), 17), dtype=np.float32)
    boundaries = np.searchsorted(novel, offsets)
    for start in range(0, fit.shape[0], 128):
        stop = min(start + 128, fit.shape[0])
        nearby_scores = (near[start:stop] @ fit).tocsr()
        for user in range(start, stop):
            left, right = boundaries[user:user+2]
            if left == right:
                continue
            candidates = products[novel[left:right]]
            history = fit.indices[fit.indptr[user]:fit.indptr[user+1]]
            sim = (text[candidates] @ text[history].T).toarray() * .5
            winner = sim.argmax(axis=1)
            strongest = sim[np.arange(len(candidates)), winner]
            second = np.partition(sim, -2, axis=1)[:, -2] if len(history) > 1 else strongest
            joint = co[candidates][:, history].toarray()
            review = np.array([properties[user, item] for item in history])
            age = (review[:, 1].max() - review[:, 1]) / 86_400_000
            same_store = (stores[candidates, None] == stores[history]) & (stores[candidates, None] != "")
            same_leaf = (leaves[candidates, None] == leaves[history]) & (leaves[candidates, None] != "")
            index = np.arange(len(candidates))
            result[left:right, :14] = np.column_stack((
                strongest, sim.mean(axis=1), second, joint.max(axis=1), joint.sum(axis=1),
                (joint > 0).sum(axis=1), (joint >= 5).sum(axis=1),
                same_store.sum(axis=1), same_leaf.sum(axis=1), same_store[index, winner],
                same_leaf[index, winner], review[winner, 0], np.log1p(age[winner]),
                (joint @ review[:, 0]) / np.maximum(joint.sum(axis=1), 1),
            ))
            result[left:right, 15] = (nearby_scores[user-start, candidates].toarray().ravel()
                                      / np.sqrt(popularity[candidates]))
    return novel, result


def expanded_features(x, items, offsets, truth, state, train, metadata):
    fit = state[0]
    expanded, lookup, latent, labels, new_offsets = latent_candidates(fit, items, offsets, truth, metadata)
    frequency = fit.getnnz(axis=0)
    print("Latent candidate pool ready", flush=True)
    novel, novel_features = complete_novel_features(fit, state[1], expanded, lookup, new_offsets, train, metadata)
    print("Added title, co-review and order scores for novel candidates", flush=True)

    def features(indices):
        owner = np.searchsorted(new_offsets, indices, side="right") - 1
        products = expanded[indices]
        source = lookup[indices]
        old = source >= 0
        values = np.full((len(indices), 25), np.nan, dtype=np.float32)
        values[old] = x[source[old], :25]
        values[~old, :6] = 0
        values[~old, 6] = np.log1p(frequency[products[~old]])
        values[~old, 7] = np.diff(fit.indptr)[owner[~old]]
        values[~old, 8:25] = novel_features[np.searchsorted(novel, indices[~old])]
        return np.column_stack((
            extend(values, indices, new_offsets, expanded, state),
            latent[indices], old.astype(np.float32),
        ))

    return expanded, lookup, latent, labels, new_offsets, features
