import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")

from encore_py.baselines import popularity
from encore_py.constants import VAL_SIZE
from encore_py.data.eventfile import positive_listens
from encore_py.data.split import temporal_split
from encore_py.eval.metrics import build_targets, evaluate
from encore_py.retrieval.export import (
    export_encoder, load_checkpoint, parity, read_vectors, write_offline_metrics, write_sample_tastes,
    write_track_vectors,
)
from encore_py.retrieval.model import SequenceEncoder
from encore_py.retrieval.sequences import WindowSampler, histories, last_window, to_indices
from encore_py.retrieval.train import Config, save_checkpoint, train

SMALL = Config(dim=32, length=50, layers=1, heads=2, batch=64, negatives=256, steps=300)


@pytest.fixture(scope="module")
def trained(events):
    positives = positive_listens(events)
    model, item_ids, metrics = train(positives, SMALL, device="cpu", log_every=10_000)
    return positives, model, item_ids, metrics


def test_indices_and_histories():
    item_ids = np.array([10, 20, 30])
    assert to_indices(item_ids, np.array([20, 5, 30, 99])).tolist() == [2, 0, 3, 0]
    events = np.zeros(4, [("uid", "<u4"), ("item", "<u4")])
    events["uid"], events["item"] = [2, 1, 2, 1], [30, 10, 99, 20]
    users, hists = histories(events, item_ids)
    assert users.tolist() == [1, 2] and [h.tolist() for h in hists] == [[1, 2], [3]]
    assert last_window(np.array([1, 2]), 4).tolist() == [0, 0, 1, 2]


def test_windows_are_left_padded_runs_of_one_history():
    hists = [np.arange(1, 8), np.arange(100, 103)]
    inputs, targets = WindowSampler(hists, length=4, seed=1).batch(200)
    assert (inputs[:, 1:] == targets[:, :-1]).all()
    for row in np.concatenate([inputs, targets[:, -1:]], axis=1):
        plays = row[row > 0]
        assert (row[:len(row) - len(plays)] == 0).all()     # padding only on the left
        assert (np.diff(plays) == 1).all()                  # consecutive plays, one listener
        assert plays[-1] <= 7 or plays[0] >= 100


def test_a_later_play_cannot_change_earlier_positions():
    model = SequenceEncoder(num_items=20, dim=16, length=8, layers=2, heads=2).eval()
    history = torch.tensor([[0, 0, 3, 5, 7, 9, 11, 13]])
    changed = history.clone()
    changed[0, -1] = 4
    with torch.no_grad():
        a, b = model.hidden(history), model.hidden(changed)
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6)
    assert not torch.allclose(a[:, -1], b[:, -1], atol=1e-6)


def test_short_training_beats_popularity(trained):
    positives, _, _, metrics = trained
    split = temporal_split(positives, val_size=VAL_SIZE)
    baseline = evaluate(popularity.rank(split.train), build_targets(split.val),
                        np.unique(split.train["item"]).size)
    assert metrics["ndcg@100"] > baseline["ndcg@100"]


def test_export_matches_pytorch_and_round_trips(trained, tmp_path):
    positives, model, item_ids, _ = trained
    save_checkpoint(tmp_path / "retrieval.pt", model, item_ids, SMALL)
    loaded, loaded_ids = load_checkpoint(tmp_path / "retrieval.pt")
    assert np.array_equal(loaded_ids, item_ids)

    write_track_vectors(tmp_path / "track_vectors.bin", loaded, loaded_ids)
    ids, vectors = read_vectors(tmp_path / "track_vectors.bin")
    assert np.array_equal(ids, item_ids)
    assert np.array_equal(vectors, loaded.items.weight[1:].detach().numpy())

    export_encoder(loaded, tmp_path / "user_encoder.onnx")
    windows = np.random.default_rng(0).integers(0, len(item_ids) + 1, (5, SMALL.length))
    assert parity(loaded, tmp_path / "user_encoder.onnx", windows) < 1e-4

    split = temporal_split(positives)
    write_sample_tastes(tmp_path / "sample_tastes.bin", loaded, loaded_ids, split.train, count=20)
    listeners, tastes = read_vectors(tmp_path / "sample_tastes.bin")
    assert len(np.unique(listeners)) == 20 and tastes.shape == (20, SMALL.dim)

    metrics = write_offline_metrics(tmp_path / "offline_metrics.txt", loaded, loaded_ids, split.train, split.test)
    written = dict(line.split() for line in (tmp_path / "offline_metrics.txt").read_text().splitlines())
    assert set(written) == set(metrics) and abs(float(written["ndcg@10"]) - metrics["ndcg@10"]) < 1e-9


def test_a_listener_with_no_known_tracks_is_scored_as_a_miss(trained, tmp_path):
    # A model trained with days held out meets listeners whose every play is of a track it has
    # never seen. The service gives them an empty list, and the offline metrics must count them.
    positives, model, item_ids, _ = trained
    split = temporal_split(positives)
    before = write_offline_metrics(tmp_path / "before.txt", model, item_ids, split.train, split.test)

    stranger = np.zeros(1, split.train.dtype)
    stranger["uid"], stranger["item"], stranger["ts"] = 10**6, 10**7, split.train["ts"][-1]
    played = stranger.copy()
    played["ts"] = split.test["ts"][-1]
    after = write_offline_metrics(tmp_path / "after.txt", model, item_ids, np.concatenate([split.train, stranger]),
                                  np.concatenate([split.test, played]))
    listeners = len(np.unique(split.test["uid"]))
    assert after["ndcg@10"] == pytest.approx(before["ndcg@10"] * listeners / (listeners + 1))
    # One more track has been played, so the same lists cover a slightly smaller share.
    assert after["coverage@100"] < before["coverage@100"]
