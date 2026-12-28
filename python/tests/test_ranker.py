from pathlib import Path

import numpy as np
import pytest

lightgbm = pytest.importorskip("lightgbm")

from encore_py.data.eventfile import RECORD
from encore_py.ranker.audit import audit, expected
from encore_py.ranker.featurelog import FeatureLog, join_labels, read_feature_log, row_dtype, write_feature_log
from encore_py.ranker.train import Settings, train
from encore_py.ranker.treefile import read_ranker, score, trees_of, write_ranker

DATA = Path(__file__).parent / "data"
JAVA_RESOURCES = Path(__file__).parents[2] / "java" / "encore-core" / "src" / "test" / "resources"


def plays(rows: list[tuple[int, int, int]]) -> np.ndarray:
    """Positive listens from (ts, uid, item)."""
    events = np.zeros(len(rows), RECORD)
    events["ts"], events["uid"], events["item"] = zip(*rows)
    events["ratio"] = 100
    return events


def make_log(names: list[str], rows: list[tuple], gap: int = 100, label_seconds: int = 1000) -> FeatureLog:
    """A log from (request, uid, ts, track, [features])."""
    data = np.zeros(len(rows), row_dtype(len(names)))
    for i, (request, uid, ts, track, features) in enumerate(rows):
        data[i] = (request, uid, ts, track, features)
    return FeatureLog(names, gap, label_seconds, 3, data)


def test_reads_the_file_the_java_writer_produces(tmp_path):
    # tests/data/feature-log-sample.bin is written by the Java FeatureLog; FeatureLogTest on the
    # Java side checks that the writer still produces exactly these bytes.
    log = read_feature_log(DATA / "feature-log-sample.bin")
    assert log.names == ["retrieval_score", "track_plays"]
    assert (log.gap, log.label_seconds, log.candidates) == (1800, 86_400, 3)
    assert log.rows["request"].tolist() == [0, 0, 0, 1]
    assert log.rows["uid"].tolist() == [7, 7, 7, 9]
    assert log.rows["ts"].tolist() == [5000] * 4
    assert log.rows["track"].tolist() == [100, 101, 102, 300]
    assert log.rows["features"].tolist() == [[2.5, 4.0], [1.25, 0.0], [-0.5, 9.0], [0.125, 1.0]]

    write_feature_log(tmp_path / "again.bin", log)
    assert (tmp_path / "again.bin").read_bytes() == (DATA / "feature-log-sample.bin").read_bytes()
    java_copy = JAVA_RESOURCES / "feature-log-sample.bin"
    if java_copy.exists():
        assert java_copy.read_bytes() == (DATA / "feature-log-sample.bin").read_bytes()


def test_an_unfinished_log_is_rejected(tmp_path):
    whole = (DATA / "feature-log-sample.bin").read_bytes()
    (tmp_path / "cut.bin").write_bytes(whole[:-5])
    with pytest.raises(ValueError):
        read_feature_log(tmp_path / "cut.bin")


def test_a_label_is_a_play_by_that_listener_inside_the_window():
    log = make_log(["f"], [
        (0, 1, 1000, 50, [0]),   # listener 1 plays 50 at 1500: inside the window
        (0, 1, 1000, 51, [0]),   # played only by listener 2
        (0, 1, 1000, 52, [0]),   # played at 999, before the request
        (0, 1, 1000, 53, [0]),   # played at 2000, exactly when the window closes
        (1, 2, 1000, 51, [0]),
        (2, 1, 2000, 50, [0]),   # a later request: the play at 1500 is in its past
        (2, 1, 2000, 53, [0]),
    ])
    positives = plays([(999, 1, 52), (1000, 2, 51), (1500, 1, 50), (2000, 1, 53)])
    assert join_labels(log, positives).tolist() == [True, False, False, False, True, False, True]


def synthetic_log(days: int = 3, requests_per_day: int = 150, candidates: int = 20, seed: int = 0):
    """Requests where retrieval order is noise and the played candidates are the ones with a high
    second feature, so a ranker has something to learn that retrieval order does not give."""
    rng = np.random.default_rng(seed)
    names = ["retrieval_rank", "signal", "noise"]
    rows, positives, request = [], [], 0
    for day in range(days):
        ts = 10_000 + 1000 * day
        for uid in range(requests_per_day):
            signal = rng.random(candidates)
            for rank in range(candidates):
                track = 1000 * uid + rank
                rows.append((request, uid, ts, track, [rank, signal[rank], rng.random()]))
                if signal[rank] > 0.8 and rng.random() < 0.9:
                    positives.append((ts + 1 + rank, uid, track))
            request += 1
    positives.sort()
    return make_log(names, rows), plays(positives)


@pytest.fixture(scope="module")
def trained():
    log, positives = synthetic_log()
    return log, train(log, positives, Settings(rounds=60, min_leaf=5))


def test_the_ranker_beats_retrieval_order_on_the_held_out_day(trained):
    _, result = trained
    report = result.report
    assert report["days"] == 3 and report["requests"] == 450
    assert report["ranker"]["ndcg@10"] > report["retrieval"]["ndcg@10"] + 0.2
    assert max(report["importance"], key=report["importance"].get) == "signal"


def test_the_exported_file_scores_exactly_as_lightgbm_does(trained, tmp_path):
    log, result = trained
    write_ranker(tmp_path / "ranker.bin", log.names, result.trees)
    names, trees = read_ranker(tmp_path / "ranker.bin")
    assert names == log.names and len(trees) == result.booster.num_trees() > 1

    features = np.asarray(log.rows["features"][:500])
    assert np.array_equal(score(trees, features), result.booster.predict(features))


def test_a_model_that_routes_missing_values_cannot_be_exported():
    rng = np.random.default_rng(0)
    features = rng.random((400, 2))
    features[rng.random(400) < 0.3, 0] = np.nan
    data = lightgbm.Dataset(features, (np.nan_to_num(features[:, 0], nan=1.0) > 0.5).astype(int))
    booster = lightgbm.train({"objective": "binary", "verbose": -1, "min_data_in_leaf": 5}, data, 3)
    with pytest.raises(ValueError):
        trees_of(booster)


def test_training_needs_a_day_to_hold_out():
    log, positives = synthetic_log(days=1)
    with pytest.raises(ValueError):
        train(log, positives)


STORE_FEATURES = ["listener_plays", "listener_recent_plays", "listener_idle_seconds", "track_plays",
                  "track_recent_plays", "track_last_played_seconds", "artist_plays", "artist_share",
                  "track_popularity_1h"]


def test_the_audit_recomputes_features_from_events_before_the_cut_off():
    # The same case as CandidateFeaturesTest on the Java side, with a gap of 600 seconds and one
    # more play inside the gap, which must not count.
    positives = plays([(1000, 1, 10), (2000, 1, 11), (3000, 2, 10), (4000, 1, 10), (5000, 1, 12), (8100, 1, 10)])
    artists = (np.array([10, 11, 12], np.uint32), np.array([500, 500, 600], np.uint32))
    log = make_log(["retrieval_score"] + STORE_FEATURES,
                   [(0, 1, 8600, 10, [0] * 10), (0, 1, 8600, 12, [0] * 10), (0, 1, 8600, 13, [0] * 10)], gap=600)
    values = expected(log, positives, artists, np.arange(3), window=3)

    def weight(age):
        return 0.9 ** (age / 3600)

    assert "retrieval_score" not in values
    assert [values[name].tolist() for name in STORE_FEATURES[:8]] == [
        [4, 4, 4], [3, 3, 3], [3600, 3600, 3600], [3, 1, 0], [1, 1, 0], [4600, 3600, -1], [3, 1, 0],
        [0.75, 0.25, 0.0]]
    assert values["track_popularity_1h"] == pytest.approx([weight(7600) + weight(5600) + weight(4600), 0.9, 0.0])


def test_the_audit_passes_a_correct_log_and_catches_a_future_read():
    positives = plays([(1000, 1, 10), (2000, 1, 11), (3000, 2, 10), (4000, 1, 10), (5000, 1, 12), (8100, 1, 10)])
    artists = (np.array([10, 11, 12], np.uint32), np.array([500, 500, 600], np.uint32))
    names = ["retrieval_score"] + STORE_FEATURES
    blank = make_log(names, [(0, 1, 8600, 10, [0] * 10), (0, 1, 8600, 12, [0] * 10)], gap=600)
    values = expected(blank, positives, artists, np.arange(2), window=3)
    correct = make_log(names, [(0, 1, 8600, track, [0] + [values[name][i] for name in STORE_FEATURES])
                               for i, track in enumerate([10, 12])], gap=600)
    assert audit(correct, positives, artists, window=3)["mismatches"] == 0

    # Had the service read the play at 8100, inside the gap, these are the features it would have logged.
    leaked = FeatureLog(names, 0, correct.label_seconds, correct.candidates, correct.rows)
    seen = expected(leaked, positives, artists, np.arange(2), window=3)
    wrong = make_log(names, [(0, 1, 8600, track, [0] + [seen[name][i] for name in STORE_FEATURES])
                             for i, track in enumerate([10, 12])], gap=600)
    result = audit(wrong, positives, artists, window=3)
    assert result["mismatches"] > 0 and result["values"] == 18
