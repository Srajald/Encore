import numpy as np

from encore_py.constants import DAY, GAP, TEST_TIMESTAMP, VAL_SIZE
from encore_py.data.split import temporal_split


def test_boundaries_and_gaps(events):
    split = temporal_split(events, val_size=VAL_SIZE)
    val_start = TEST_TIMESTAMP - GAP - VAL_SIZE
    assert split.train["ts"].max() < val_start - GAP
    assert split.val["ts"].min() >= val_start
    assert split.val["ts"].max() < TEST_TIMESTAMP - GAP
    assert split.test["ts"].min() >= TEST_TIMESTAMP


def test_without_validation_train_runs_up_to_the_test_gap(events):
    split = temporal_split(events)
    assert split.val is None
    assert len(split.train) == (events["ts"] < TEST_TIMESTAMP - GAP).sum()


def test_evaluation_keeps_only_listeners_seen_in_train():
    events = np.zeros(4, [("ts", "<u4"), ("uid", "<u4")])
    events["ts"] = [10, 20, 100, 100]
    events["uid"] = [1, 2, 2, 3]
    split = temporal_split(events, test_ts=100, gap=5)
    assert split.test["uid"].tolist() == [2]


def test_holding_out_several_days_ends_training_where_the_first_logged_day_is_cut_off(events):
    # The Java feature log covers `days` days ending at the test gap, and freezes each day's
    # features one gap before the day starts. Training with those days held out must stop there.
    days = 3
    first_logged_day = TEST_TIMESTAMP - GAP - days * DAY
    split = temporal_split(events, val_size=days * DAY)
    assert len(split.train) == (events["ts"] < first_logged_day - GAP).sum()
    assert split.val["ts"].min() >= first_logged_day
    assert split.val["ts"].max() < TEST_TIMESTAMP - GAP
