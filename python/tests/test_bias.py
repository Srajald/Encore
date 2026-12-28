import numpy as np
import polars as pl
import pytest

from encore_py.data.convert import convert
from encore_py.data.eventfile import ORGANIC_BIT, RECORD, is_organic, positive_listens, read_events
from encore_py.data.split import temporal_split
from encore_py.data.synthetic import write_synthetic
from encore_py.eval.bias import by_source, hit_tracks, report, run, score
from encore_py.eval.metrics import Ranked, pad


@pytest.fixture(scope="module")
def pushed_events(tmp_path_factory):
    """Synthetic data where most non-organic plays went to hit tracks, whatever the listener's taste."""
    root = tmp_path_factory.mktemp("pushed")
    path = root / "events.bin"
    convert(write_synthetic(root / "yambda", pushed=0.8), path)
    return path


def plays(rows: list[tuple[int, int, int, bool]]) -> np.ndarray:
    """Positive listens from (ts, uid, item, organic)."""
    events = np.zeros(len(rows), RECORD)
    events["ts"], events["uid"], events["item"], organic = zip(*rows)
    events["ratio"] = 100
    events["flags"] = np.where(organic, ORGANIC_BIT, 0)
    return events


def test_pushing_changes_only_non_organic_plays(source, tmp_path):
    plain = pl.read_parquet(source / "listens.parquet")
    pushed = pl.read_parquet(write_synthetic(tmp_path / "pushed", pushed=0.8) / "listens.parquet")
    changed = (plain["item_id"] != pushed["item_id"]).to_numpy()
    assert changed.any() and not changed[plain["is_organic"].to_numpy() == 1].any()
    assert plain.drop("item_id").equals(pushed.drop("item_id"))
    again = pl.read_parquet(write_synthetic(tmp_path / "plain") / "listens.parquet")
    assert plain.equals(again)   # the default dataset is unchanged by the new option


def test_lists_are_scored_against_each_kind_of_play():
    # Listener 1 chose track 10 and was pushed track 20. Listener 2 was pushed track 20. Listener 3 has no list.
    test = plays([(100, 1, 10, True), (110, 1, 20, False), (120, 2, 20, False), (130, 3, 10, True)])
    ranked = Ranked(np.array([1, 2]), np.array([[20, 10], [30, 20]]))
    row = score(ranked, test, np.array([1, 2, 3]), num_items=4, hits=np.array([20]))

    d0, d1 = 1.0, 1.0 / np.log2(3)
    assert row["all"]["ndcg@10"] == pytest.approx((1.0 + d1 / d0 + 0.0) / 3)
    assert row["organic"]["ndcg@10"] == pytest.approx((d1 / d0 + 0.0) / 2)      # listeners 1 and 3
    assert row["recommended"]["ndcg@10"] == pytest.approx((1.0 + d1 / d0) / 2)  # listeners 1 and 2
    assert row["hit_share"] == pytest.approx(2 / 4)   # track 20 holds two of the four places shown


def test_padding_gives_unranked_listeners_an_empty_list():
    padded = pad(Ranked(np.array([2, 5]), np.array([[7, 8], [9, 7]])), np.array([1, 2, 5, 6]))
    assert padded.items.tolist() == [[-1, -1], [7, 8], [9, 7], [-1, -1]]


def test_the_report_shows_the_push_towards_hits(pushed_events):
    rows, facts = run(pushed_events, knn_hours=(0.5,))
    assert [(row["model"], row["trained_on"]) for row in rows] == [
        ("MostPop", "all"), ("MostPop", "organic"), ("ItemKNN", "all"), ("ItemKNN", "organic")]
    assert facts["test"]["organic"] + facts["test"]["recommended"] == facts["test"]["all"]
    # Recommended plays pile onto the most-played tracks; organic ones follow taste.
    assert facts["on_hits"]["recommended"] > 2 * facts["on_hits"]["organic"]

    most_pop = rows[0]
    # A popularity list looks far better against plays the old recommender pushed than against free choices.
    assert most_pop["recommended"]["ndcg@10"] > 2 * most_pop["organic"]["ndcg@10"]
    assert most_pop["hit_share"] == 1.0
    # Fitting ItemKNN on organic plays moves its lists away from the hits.
    assert rows[3]["hit_share"] < rows[2]["hit_share"]

    text = report(rows, facts)
    assert "## NDCG@10 by kind of play" in text and "| ItemKNN | organic plays |" in text


def test_hit_tracks_are_the_most_played(pushed_events):
    train = temporal_split(positive_listens(read_events(pushed_events))).train
    hits = hit_tracks(train, 0.01)
    tracks, counts = np.unique(train["item"], return_counts=True)
    assert len(hits) == round(len(tracks) * 0.01)
    assert counts[np.isin(tracks, hits)].min() >= np.sort(counts)[-len(hits)]
    parts = by_source(train)
    assert len(parts["organic"]) + len(parts["recommended"]) == len(train)
    assert is_organic(parts["organic"]).all() and not is_organic(parts["recommended"]).any()


def test_a_model_can_be_trained_on_organic_plays_only(pushed_events, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    from encore_py.retrieval.export import write_offline_metrics
    from encore_py.retrieval.train import Config, save_checkpoint, train

    positives = positive_listens(read_events(pushed_events))
    small = Config(dim=16, length=20, layers=1, heads=2, batch=32, negatives=64, steps=30)
    model, item_ids, metrics = train(positives, small, final=True, device="cpu", log_every=10_000,
                                     organic_only=True)
    split = temporal_split(positives)
    organic_tracks = np.unique(split.train["item"][is_organic(split.train)])
    assert np.array_equal(item_ids, organic_tracks) and 0 <= metrics["ndcg@10"] <= 1

    written = write_offline_metrics(tmp_path / "offline.txt", model, item_ids, split.train, split.test)
    assert {"ndcg@10", "organic.ndcg@10", "recommended.ndcg@10", "organic.recall@100"} <= set(written)
    assert "organic.coverage@10" not in written

    save_checkpoint(tmp_path / "organic.pt", model, item_ids, small, organic_only=True)
    rows, _ = run(pushed_events, knn_hours=(0.5,), model_organic=tmp_path / "organic.pt")
    assert ("Retrieval model", "organic") in [(row["model"], row["trained_on"]) for row in rows]
