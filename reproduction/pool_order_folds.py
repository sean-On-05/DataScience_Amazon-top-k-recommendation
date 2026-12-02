"""Convert a per-user score vector to reciprocal rank points."""

import numpy as np


def rank_points(scores, ids):
    order = np.lexsort((ids, -scores))
    points = np.empty(len(ids))
    points[order] = 1 / (21 + np.arange(len(ids)))
    return points
