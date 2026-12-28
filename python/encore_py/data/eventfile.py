"""Binary event file shared by Python and Java. Format: docs/event-file.md."""

from pathlib import Path

import numpy as np

from encore_py.constants import LISTEN_THRESHOLD

MAGIC = b"ENCEVT01"

HEADER = np.dtype([
    ("magic", "S8"),
    ("record_size", "<u4"),
    ("count", "<u8"),
    ("min_ts", "<u4"),
    ("max_ts", "<u4"),
    ("reserved", "<u4"),
])

RECORD = np.dtype([
    ("ts", "<u4"),
    ("uid", "<u4"),
    ("item", "<u4"),
    ("track_len", "<u2"),
    ("ratio", "u1"),
    ("flags", "u1"),
])

LISTEN, LIKE, DISLIKE, UNLIKE, UNDISLIKE = range(5)
TYPE_MASK = 0x7F
ORGANIC_BIT = 0x80


def write_events(path: Path, records: np.ndarray) -> None:
    header = np.zeros(1, HEADER)
    header["magic"] = MAGIC
    header["record_size"] = RECORD.itemsize
    header["count"] = len(records)
    if len(records):
        header["min_ts"] = records["ts"][0]
        header["max_ts"] = records["ts"][-1]
    with open(path, "wb") as f:
        header.tofile(f)
        records.tofile(f)


def read_events(path: Path) -> np.ndarray:
    """Memory-maps the records, so a 47M-event file opens instantly."""
    header = np.fromfile(path, HEADER, count=1)[0]
    if header["magic"] != MAGIC or header["record_size"] != RECORD.itemsize:
        raise ValueError(f"{path} is not an Encore event file")
    return np.memmap(path, RECORD, mode="r", offset=HEADER.itemsize, shape=(int(header["count"]),))


def event_type(records: np.ndarray) -> np.ndarray:
    return records["flags"] & TYPE_MASK


def is_organic(records: np.ndarray) -> np.ndarray:
    return (records["flags"] & ORGANIC_BIT) != 0


def positive_listens(records: np.ndarray, threshold: int = LISTEN_THRESHOLD) -> np.ndarray:
    mask = (event_type(records) == LISTEN) & (records["ratio"] >= threshold)
    return np.asarray(records[mask])
