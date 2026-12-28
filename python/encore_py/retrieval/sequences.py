"""Listening histories as sequences of track indices.

Index 0 is padding. Index i + 1 is the i-th track id of the training catalogue
in ascending order, which is also the row order of the exported track vectors."""

import numpy as np


def to_indices(item_ids: np.ndarray, tracks: np.ndarray) -> np.ndarray:
    """Catalogue index of each track, or 0 for a track outside the catalogue."""
    pos = np.searchsorted(item_ids, tracks)
    pos[pos == len(item_ids)] = 0
    return np.where(item_ids[pos] == tracks, pos + 1, 0)


def histories(events: np.ndarray, item_ids: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Each listener's plays in time order, as catalogue indices. Events must be time-sorted."""
    idx = to_indices(item_ids, events["item"])
    uid, idx = events["uid"][idx > 0], idx[idx > 0]
    order = np.argsort(uid, kind="stable")
    users, starts = np.unique(uid[order], return_index=True)
    return users, np.split(idx[order], starts[1:])


def last_window(history: np.ndarray, length: int) -> np.ndarray:
    """The most recent `length` plays, left-padded with zeros."""
    window = np.zeros(length, np.int64)
    tail = history[-length:]
    if len(tail):
        window[-len(tail):] = tail
    return window


class WindowSampler:
    """Draws training windows: `length` consecutive plays as inputs and the same
    plays shifted by one as targets. Listeners are drawn in proportion to their
    history length, so every play is equally likely to be a target."""

    def __init__(self, histories: list[np.ndarray], length: int, seed: int = 0):
        histories = [h for h in histories if len(h) >= 2]
        self.flat = np.concatenate(histories)
        self.lens = np.array([len(h) for h in histories])
        self.starts = np.cumsum(self.lens) - self.lens
        self.weights = self.lens / self.lens.sum()
        self.length = length
        self.rng = np.random.default_rng(seed)

    def batch(self, size: int) -> tuple[np.ndarray, np.ndarray]:
        u = self.rng.choice(len(self.lens), size, p=self.weights)
        end = self.rng.integers(2, self.lens[u] + 1)
        # Positions within the listener's history; negative ones fall before its start.
        offsets = end[:, None] - (self.length + 1) + np.arange(self.length + 1)
        plays = self.flat[self.starts[u][:, None] + np.maximum(offsets, 0)]
        window = np.where(offsets >= 0, plays, 0)
        return window[:, :-1], window[:, 1:]
