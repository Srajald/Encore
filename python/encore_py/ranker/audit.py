"""Checks that logged features contain nothing from the future.

For a sample of rows in the feature log, this recomputes every feature that
comes from the feature store, in Python, from the event file alone, using only
events older than the request's cut-off (the request time minus the gap). The
values must equal what the Java service logged. A feature that had seen a later
event, or that the two sides define differently, shows up as a mismatch.

The three retrieval features are not recomputed here; the replay report checks
retrieval against Python separately."""

import argparse
from pathlib import Path

import numpy as np

from encore_py.constants import HOUR
from encore_py.data.artists import read_track_artists
from encore_py.data.eventfile import positive_listens, read_events
from encore_py.ranker.featurelog import FeatureLog, read_feature_log

WINDOW = 200            # recent plays kept per listener; FeatureConfig.standard() on the Java side
POPULARITY = "track_popularity_"
TOLERANCE = 1e-5        # relative; the Java side decays counters step by step and stores 32-bit floats


def _groups(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Positions sorted by key (time order kept within a key), with each key's start."""
    order = np.argsort(keys, kind="stable")
    uniq, starts = np.unique(keys[order], return_index=True)
    return order, uniq, np.r_[starts, len(keys)]


def _slice(order: np.ndarray, uniq: np.ndarray, bounds: np.ndarray, key: int) -> np.ndarray:
    at = np.searchsorted(uniq, key)
    if at == len(uniq) or uniq[at] != key:
        return order[:0]
    return order[bounds[at]:bounds[at + 1]]


def expected(log: FeatureLog, positives: np.ndarray, artists: tuple[np.ndarray, np.ndarray] | None,
             rows: np.ndarray, window: int = WINDOW) -> dict[str, np.ndarray]:
    """The store features for the given rows, from events before each row's cut-off."""
    map_tracks, map_artists = artists if artists is not None else (np.zeros(0, np.uint32), np.zeros(0, np.uint32))

    def artist_of(items: np.ndarray) -> np.ndarray:
        at = np.minimum(np.searchsorted(map_tracks, items), max(len(map_tracks) - 1, 0))
        found = (map_tracks[at] == items) if len(map_tracks) else np.zeros(len(items), bool)
        return np.where(found, map_artists[at].astype(np.int64) if len(map_tracks) else 0, -1)

    horizons = {name: float(name[len(POPULARITY):-1]) for name in log.names if name.startswith(POPULARITY)}
    out = {name: np.zeros(len(rows)) for name in log.names if not name.startswith("retrieval_")}

    row_ts = np.asarray(log.rows["ts"][rows]).astype(np.int64)
    for now in np.unique(row_ts):
        seen = positives[:np.searchsorted(positives["ts"], now - log.gap)]
        uid, item, ts = seen["uid"], seen["item"], seen["ts"].astype(np.int64)
        by_listener, by_track = _groups(uid), _groups(item)
        for i in np.flatnonzero(row_ts == now):
            listener, track = int(log.rows["uid"][rows[i]]), int(log.rows["track"][rows[i]])
            plays = _slice(*by_listener, listener)          # this listener's plays, oldest first
            recent = plays[-window:]
            same = recent[item[recent] == track]
            track_plays = _slice(*by_track, track)
            artist = artist_of(np.array([track]))[0]
            artist_plays = int((artist_of(item[plays]) == artist).sum()) if artist >= 0 else 0

            out["listener_plays"][i] = len(plays)
            out["listener_recent_plays"][i] = len(recent)
            out["listener_idle_seconds"][i] = now - ts[recent[-1]] if len(recent) else -1
            out["track_plays"][i] = len(track_plays)
            out["track_recent_plays"][i] = len(same)
            out["track_last_played_seconds"][i] = now - ts[same[-1]] if len(same) else -1
            out["artist_plays"][i] = artist_plays
            out["artist_share"][i] = artist_plays / len(plays) if len(plays) else 0
            for name, hours in horizons.items():
                out[name][i] = np.exp(np.log(0.9) / (HOUR * hours) * (now - ts[track_plays])).sum()
    return out


def audit(log: FeatureLog, positives: np.ndarray, artists: tuple[np.ndarray, np.ndarray] | None,
          sample: int = 2000, seed: int = 0, window: int = WINDOW) -> dict:
    """Compares a random sample of rows. Returns counts and the worst relative difference."""
    rows = np.sort(np.random.default_rng(seed).choice(len(log.rows), min(sample, len(log.rows)), replace=False))
    logged = np.asarray(log.rows["features"][rows]).astype(np.float64)
    result = {"rows": len(rows), "values": 0, "mismatches": 0, "worst": 0.0, "worst_feature": ""}
    for name, values in expected(log, positives, artists, rows, window).items():
        ours = values.astype(np.float32).astype(np.float64)
        theirs = logged[:, log.names.index(name)]
        difference = np.abs(ours - theirs) / np.maximum(np.abs(ours), 1e-12)
        difference[ours == theirs] = 0
        result["values"] += len(rows)
        result["mismatches"] += int((difference > TOLERANCE).sum())
        if len(rows) and difference.max() > result["worst"]:
            result["worst"], result["worst_feature"] = float(difference.max()), name
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=Path("artifacts/features.bin"))
    parser.add_argument("--events", type=Path, default=Path("data/events.bin"))
    parser.add_argument("--artists", type=Path, help="track_artists.bin, when the service was given one")
    parser.add_argument("--sample", type=int, default=2000, help="rows to recompute")
    args = parser.parse_args()

    log = read_feature_log(args.log)
    artists = read_track_artists(args.artists) if args.artists else None
    result = audit(log, positive_listens(read_events(args.events)), artists, args.sample)
    print(f"recomputed {result['values']:,} feature values from {result['rows']:,} logged rows: "
          f"{result['mismatches']:,} differ; largest relative difference {result['worst']:.1e}"
          + (f" ({result['worst_feature']})" if result["worst_feature"] else ""))
    if result["mismatches"]:
        raise SystemExit("logged features do not match the event file")


if __name__ == "__main__":
    main()
