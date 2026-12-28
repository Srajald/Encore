import numpy as np

from encore_py.baselines import itemknn, popularity
from encore_py.baselines.run import report, run
from encore_py.data.eventfile import RECORD, positive_listens
from encore_py.data.split import temporal_split


def plays(rows):
    events = np.zeros(len(rows), RECORD)
    events["ts"], events["uid"], events["item"] = zip(*rows)
    return events


def test_mostpop_counts_plays_and_decaypop_prefers_recent_ones():
    train = plays([(0, 1, 7), (0, 2, 7), (0, 3, 7), (36000, 1, 8), (36000, 2, 8)])
    assert popularity.top_items(train, hours=0, n=2).tolist() == [7, 8]
    assert popularity.top_items(train, hours=1, n=2).tolist() == [8, 7]


def test_itemknn_recommends_co_played_tracks():
    # Listeners 1 and 2 share track 10; listener 2 also played 11, listener 3 only 12.
    train = plays([(0, 1, 10), (0, 2, 10), (5, 2, 11), (5, 3, 12)])
    ranked = itemknn.rank(train, hours=1, n=3, users=np.array([1]))
    assert ranked.items[0].tolist() == [10, 11, -1]


def test_itemknn_zero_hours_uses_only_the_latest_plays():
    # Listener 1 played 10 long ago (co-played with 11) and 20 just now (co-played with 21).
    train = plays([(0, 1, 10), (0, 2, 10), (0, 2, 11), (50, 1, 20), (50, 3, 20), (50, 3, 21)])
    latest_only = itemknn.rank(train, hours=0, n=4, users=np.array([1])).items[0].tolist()
    assert latest_only[0] == 20 and 21 in latest_only and 11 not in latest_only
    assert 11 in itemknn.rank(train, hours=1, n=4, users=np.array([1])).items[0].tolist()


def test_itemknn_dense_and_sparse_paths_agree(events):
    train = temporal_split(positive_listens(events)).train
    users = np.unique(train["uid"])[:50]
    dense = itemknn.rank(train, hours=2, n=3000, users=users, dense_above=0)
    sparse = itemknn.rank(train, hours=2, n=3000, users=users, dense_above=2)
    # n covers the whole catalogue, so both must return the same set of scored tracks.
    assert all(set(a) == set(b) for a, b in zip(dense.items.tolist(), sparse.items.tolist()))
    assert (dense.items[:, 0] == sparse.items[:, 0]).mean() > 0.9


def test_end_to_end_personalisation_beats_popularity(events_path):
    rows, stats = run(events_path, knn_hours=(2.0,), pop_hours=(24,))
    by_model = {row["model"]: row for row in rows}
    assert by_model["ItemKNN"]["ndcg@10"] > by_model["MostPop"]["ndcg@10"]
    assert "ItemKNN" in report(rows, stats)
