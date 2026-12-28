"""Popularity baselines: every listener gets the same list.

hours == 0 is MostPop (plain play counts). hours > 0 is DecayPop, where a play
loses 10% of its weight for every `hours` of age."""

import numpy as np

from encore_py.eval.metrics import Ranked


def decay_rate(hours: float) -> float:
    """Exponent per second of age, so that weight = exp(age * rate) = 0.9 ** (age / hours)."""
    return np.log(0.9) / (3600.0 * hours)


def top_items(train: np.ndarray, hours: float, n: int) -> np.ndarray:
    items, inverse = np.unique(train["item"], return_inverse=True)
    if hours == 0:
        scores = np.bincount(inverse).astype(np.float64)
    else:
        age = (train["ts"].max() - train["ts"]).astype(np.float64)
        scores = np.bincount(inverse, weights=np.exp(age * decay_rate(hours)))
    return items[np.lexsort((items, -scores))[:n]]


def rank(train: np.ndarray, hours: float = 0, n: int = 100, users: np.ndarray | None = None) -> Ranked:
    user_ids = np.unique(train["uid"])
    top = top_items(train, hours, n).astype(np.int64)
    return Ranked(user_ids, np.broadcast_to(top, (len(user_ids), len(top))))
