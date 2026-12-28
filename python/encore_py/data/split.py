"""Global temporal split, with the same boundaries as the Yambda benchmark."""

from dataclasses import dataclass

import numpy as np

from encore_py.constants import GAP, TEST_TIMESTAMP


@dataclass(frozen=True)
class Split:
    train: np.ndarray
    val: np.ndarray | None
    test: np.ndarray


def temporal_split(events: np.ndarray, test_ts: int = TEST_TIMESTAMP, gap: int = GAP,
                   val_size: int = 0) -> Split:
    """Splits time-sorted events. A gap precedes each evaluation window, and
    validation and test keep only listeners who appear in train."""
    ts = events["ts"]
    train_end = test_ts - gap - (val_size + gap if val_size else 0)

    def cut(t: int) -> int:
        return int(np.searchsorted(ts, t, side="left"))

    train = events[:cut(train_end)]
    train_users = np.unique(train["uid"])

    def known(part: np.ndarray) -> np.ndarray:
        return part[np.isin(part["uid"], train_users)]

    val = known(events[cut(test_ts - gap - val_size):cut(test_ts - gap)]) if val_size else None
    test = known(events[cut(test_ts):])
    return Split(train, val, test)
