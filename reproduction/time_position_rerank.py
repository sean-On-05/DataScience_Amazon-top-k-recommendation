"""Position density and reviewer-distance features."""

import numpy as np


def extra_features(indices, offsets, items, fit, sequence):
    owner = np.searchsorted(offsets, indices, side="right") - 1
    positions = np.empty(len(sequence), dtype=np.int32)
    positions[sequence] = np.arange(len(sequence))
    products = items[indices]
    transpose = fit.T.tocsr()
    frequency = np.diff(transpose.indptr)
    output = np.zeros((len(indices), 16), dtype=np.float32)
    by_item = np.argsort(products, kind="stable")
    boundaries = np.searchsorted(products[by_item], np.arange(fit.shape[1]+1))
    for product, (left, right) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        if left == right or not frequency[product]:
            continue
        target = by_item[left:right]
        user_positions = positions[owner[target]]
        a,b = transpose.indptr[product:product+2]
        reviewers = np.sort(positions[transpose.indices[a:b]])
        insert = np.searchsorted(reviewers,user_positions)
        prev = user_positions - reviewers[np.maximum(insert-1,0)]
        after = reviewers[np.minimum(insert,len(reviewers)-1)] - user_positions
        prev[insert==0] = len(sequence)
        after[insert==len(reviewers)] = len(sequence)
        output[target, :4] = np.column_stack((
            np.log1p(prev), np.log1p(after), np.log1p(np.minimum(prev,after)),
            np.log1p(np.abs(user_positions-np.median(reviewers)))))
        for col, width in enumerate((3,10,30,100,300,1000)):
            count=np.searchsorted(reviewers,user_positions+width,side="right")-np.searchsorted(reviewers,user_positions-width)
            local_span = np.minimum(user_positions+width,len(sequence)-1)-np.maximum(user_positions-width,0)+1
            expected=frequency[product]*local_span/len(sequence)
            output[target,4+col] = np.log1p(count)
            output[target,10+col] = np.log((count+.5)/(expected+.5))
    return output
