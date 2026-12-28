"""ItemKNN baseline, following the Yambda benchmark.

A listener's score for a track is their time-decayed play history multiplied by
a track-to-track similarity built from co-plays:

    scores = decayed @ counts.T @ normalized

counts is the listener-by-track play-count matrix, normalized is counts with
each listener's row scaled to unit length, and decayed weights each play by
0.9 ** (age / hours), with age measured from that listener's latest play."""

import numpy as np
import scipy.sparse as sp

from encore_py.baselines.popularity import decay_rate
from encore_py.eval.metrics import Ranked


def _best(idx: np.ndarray, val: np.ndarray, n: int) -> np.ndarray:
    """The n highest-scoring track indices, best first, ties broken by lower index."""
    if len(idx) > n:
        keep = np.argpartition(-val, n - 1)[:n]
        idx, val = idx[keep], val[keep]
    return idx[np.lexsort((idx, -val))]


def rank(train: np.ndarray, hours: float, n: int = 100, users: np.ndarray | None = None,
         batch: int = 64, dense_above: float = 0.25) -> Ranked:
    """Ranks tracks for `users` (default: every listener in train). hours == 0
    keeps only the plays at each listener's latest timestamp."""
    user_ids = np.unique(train["uid"])
    item_ids = np.unique(train["item"])
    u = np.searchsorted(user_ids, train["uid"])
    i = np.searchsorted(item_ids, train["item"])
    shape = (len(user_ids), len(item_ids))

    counts = sp.csr_matrix((np.ones(len(u), np.float32), (u, i)), shape=shape)

    # Events are time-sorted, so the last write per listener is their latest timestamp.
    last = np.zeros(len(user_ids), np.int64)
    last[u] = train["ts"]
    age = last[u] - train["ts"]
    weights = (age == 0) if hours == 0 else np.exp(age * decay_rate(hours))
    decayed = sp.csr_matrix((weights.astype(np.float32), (u, i)), shape=shape)
    decayed.data[decayed.data <= 1e-9] = 0
    decayed.eliminate_zeros()

    norms = np.sqrt(np.asarray(counts.multiply(counts).sum(axis=1)).ravel())
    normalized = (sp.diags(1.0 / norms) @ counts).tocsr().astype(np.float32)
    normalized_by_item = normalized.T.tocsr()
    by_item = counts.T.tocsr()

    rows = np.arange(len(user_ids)) if users is None else np.searchsorted(user_ids, users)
    ranked = np.full((len(rows), n), -1, np.int64)
    for start in range(0, len(rows), batch):
        neighbours = decayed[rows[start:start + batch]] @ by_item    # [batch, listeners]
        # Both branches compute the same scores. When most listeners are neighbours,
        # a dense product is several times faster than a sparse one.
        if neighbours.nnz > dense_above * neighbours.shape[0] * neighbours.shape[1]:
            scores = normalized_by_item @ neighbours.T.toarray()     # [tracks, batch]
            top = min(n, scores.shape[0])
            for r in range(scores.shape[1]):
                column = scores[:, r]
                idx = np.argpartition(column, -top)[-top:]
                idx = idx[column[idx] > 0]
                best = _best(idx, column[idx], n)
                ranked[start + r, :len(best)] = item_ids[best]
        else:
            scores = (neighbours @ normalized).tocsr()               # [batch, tracks]
            for r in range(scores.shape[0]):
                lo, hi = scores.indptr[r], scores.indptr[r + 1]
                best = _best(scores.indices[lo:hi], scores.data[lo:hi], n)
                ranked[start + r, :len(best)] = item_ids[best]
    return Ranked(user_ids[rows], ranked)
