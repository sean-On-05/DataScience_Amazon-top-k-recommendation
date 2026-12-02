"""Test user and item activity-period alignment on the order-aware candidate pool."""
import csv

import numpy as np

from item_cf import read_pairs

def load_dates(train):
    result = {}
    with train.open() as source:
        for row in csv.DictReader(source):
            key = int(row["user_id"]), int(row["item_id"])
            result[key] = max(result.get(key, 0), int(row["timestamp"]))
    return result


def periods(path, dates, user_count, item_count):
    user_dates = [[] for _ in range(user_count)]
    item_dates = [[] for _ in range(item_count)]
    for user, item in read_pairs(path):
        day = dates[int(user), int(item)] / 86400000
        user_dates[user].append(day)
        item_dates[item].append(day)
    def summarize(groups):
        return np.array([np.percentile(group, [0, 10, 25, 50, 75, 90, 100])
                         if group else [np.nan]*7 for group in groups], dtype=np.float32)
    return summarize(user_dates), summarize(item_dates)


def extra_features(indices, offsets, items, users, products):
    owner = np.searchsorted(offsets, indices, side="right")-1
    u, i = users[owner], products[items[indices]]
    median_diff = i[:,3]-u[:,3]
    overlap = np.maximum(np.minimum(u[:,5],i[:,5])-np.maximum(u[:,1],i[:,1]),0)
    gap = np.maximum(np.maximum(u[:,1]-i[:,5],i[:,1]-u[:,5]),0)
    return np.column_stack((
        np.log1p(np.abs(median_diff)), np.sign(median_diff),
        np.log1p(overlap), np.log1p(gap),
        np.log1p(np.maximum(i[:,0]-u[:,6],0)),
        np.log1p(np.maximum(u[:,0]-i[:,6],0)),
        np.log1p(np.abs(i[:,1]-u[:,1])),np.log1p(np.abs(i[:,5]-u[:,5])),
        np.log1p(u[:,5]-u[:,1]),np.log1p(i[:,5]-i[:,1]),
        u[:,3],i[:,3], i[:,0],
    )).astype(np.float32)
