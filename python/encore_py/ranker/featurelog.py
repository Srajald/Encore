"""Reads the feature log the Java service writes, and joins labels onto it.

Format: docs/feature-log.md. A row is one candidate track offered to one
listener, with the features the ranker would have read. A candidate's label is
whether the listener went on to play it, taken from the event file."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAGIC = b"ENCFLG01"

HEADER = np.dtype([
    ("magic", "S8"),
    ("header_bytes", "<u4"),
    ("features", "<u4"),
    ("rows", "<u8"),
    ("gap", "<u4"),
    ("label_seconds", "<u4"),
    ("candidates", "<u4"),
    ("reserved", "<u4"),
])


@dataclass(frozen=True)
class FeatureLog:
    names: list[str]
    gap: int             # seconds between the newest event a request could see and the request
    label_seconds: int   # how long after a request a play counts as its label
    candidates: int      # the most candidates any request has
    rows: np.ndarray     # request, uid, ts, track, features[len(names)]; a request's rows are consecutive


def row_dtype(features: int) -> np.dtype:
    return np.dtype([("request", "<u4"), ("uid", "<u4"), ("ts", "<u4"), ("track", "<u4"),
                     ("features", "<f4", (features,))])


def read_feature_log(path: Path) -> FeatureLog:
    """Memory-maps the rows, so a log of several gigabytes opens instantly."""
    header = np.fromfile(path, HEADER, count=1)[0]
    if header["magic"] != MAGIC:
        raise ValueError(f"{path} is not an Encore feature log")
    dtype = row_dtype(int(header["features"]))
    start, count = int(header["header_bytes"]), int(header["rows"])
    if Path(path).stat().st_size != start + count * dtype.itemsize:
        raise ValueError(f"{path} is incomplete: its writer was not closed")

    names, raw = [], Path(path).open("rb")
    with raw:
        raw.seek(HEADER.itemsize)
        for _ in range(int(header["features"])):
            length = int.from_bytes(raw.read(2), "little")
            names.append(raw.read(length).decode("utf-8"))
    rows = np.memmap(path, dtype, mode="r", offset=start, shape=(count,))
    return FeatureLog(names, int(header["gap"]), int(header["label_seconds"]), int(header["candidates"]), rows)


def write_feature_log(path: Path, log: FeatureLog) -> None:
    """Writes the same bytes the Java writer does. Used by tests."""
    encoded = [name.encode("utf-8") for name in log.names]
    header = np.zeros(1, HEADER)
    header["magic"], header["features"], header["rows"] = MAGIC, len(log.names), len(log.rows)
    header["header_bytes"] = HEADER.itemsize + sum(2 + len(name) for name in encoded)
    header["gap"], header["label_seconds"], header["candidates"] = log.gap, log.label_seconds, log.candidates
    with open(path, "wb") as f:
        header.tofile(f)
        for name in encoded:
            f.write(len(name).to_bytes(2, "little") + name)
        np.asarray(log.rows, row_dtype(len(log.names))).tofile(f)


def pair_keys(uid: np.ndarray, item: np.ndarray) -> np.ndarray:
    return (uid.astype(np.uint64) << np.uint64(32)) | item.astype(np.uint64)


def join_labels(log: FeatureLog, positives: np.ndarray) -> np.ndarray:
    """True for each row whose listener played its track within `label_seconds`
    after the request. `positives` are time-sorted positive listens."""
    labels = np.zeros(len(log.rows), bool)
    row_ts = np.asarray(log.rows["ts"])
    for ts in np.unique(row_ts):
        lo, hi = np.searchsorted(positives["ts"], [ts, ts + log.label_seconds])
        played = np.unique(pair_keys(positives["uid"][lo:hi], positives["item"][lo:hi]))
        rows = np.flatnonzero(row_ts == ts)
        labels[rows] = np.isin(pair_keys(log.rows["uid"][rows], log.rows["track"][rows]), played)
    return labels
