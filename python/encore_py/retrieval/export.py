"""Exports a trained checkpoint for the Java service: the user encoder as ONNX
and the track vectors as a flat binary file. Formats: docs/model-files.md.

With --events it also writes the taste vectors of a sample of listeners, which
the index benchmark uses as realistic queries, and the test-day metrics from
exact search in PyTorch, which the Java replay has to match."""

import argparse
from pathlib import Path

import numpy as np
import torch

from encore_py.data.eventfile import is_organic, positive_listens, read_events
from encore_py.data.split import temporal_split
from encore_py.eval.metrics import build_targets, evaluate, pad
from encore_py.retrieval.model import SequenceEncoder
from encore_py.retrieval.sequences import histories, last_window
from encore_py.retrieval.train import rank

MAGIC = b"ENCVEC01"
HEADER = np.dtype([("magic", "S8"), ("count", "<u4"), ("dim", "<u4")])


def load_checkpoint(path: Path) -> tuple[SequenceEncoder, np.ndarray]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config, item_ids = saved["config"], saved["item_ids"].numpy()
    model = SequenceEncoder(len(item_ids), config["dim"], config["length"], config["layers"],
                            config["heads"], config["dropout"])
    model.load_state_dict(saved["state"])
    return model.eval(), item_ids


def write_vectors(path: Path, ids: np.ndarray, vectors: np.ndarray) -> None:
    header = np.zeros(1, HEADER)
    header["magic"], header["count"], header["dim"] = MAGIC, vectors.shape[0], vectors.shape[1]
    with open(path, "wb") as f:
        header.tofile(f)
        ids.astype("<u4").tofile(f)
        vectors.astype("<f4").tofile(f)


def write_track_vectors(path: Path, model: SequenceEncoder, item_ids: np.ndarray) -> None:
    write_vectors(path, item_ids, model.items.weight[1:].detach().cpu().numpy())


def write_sample_tastes(path: Path, model: SequenceEncoder, item_ids: np.ndarray, train: np.ndarray,
                        count: int = 1000, seed: int = 0) -> None:
    """Taste vectors as of the test gap, for `count` randomly chosen listeners."""
    users, hists = histories(train, item_ids)
    pick = np.sort(np.random.default_rng(seed).choice(len(users), min(count, len(users)), replace=False))
    windows = np.stack([last_window(hists[i], model.length) for i in pick])
    with torch.no_grad():
        tastes = model.eval()(torch.from_numpy(windows)).numpy()
    write_vectors(path, users[pick], tastes)


def write_offline_metrics(path: Path, model: SequenceEncoder, item_ids: np.ndarray, train: np.ndarray,
                          test: np.ndarray) -> dict[str, float]:
    """Scores every listener's list against the test day and writes one `name value` line per metric.
    Lines starting `organic.` and `recommended.` score the same lists against those plays only.

    Coverage is a share of the tracks played before the test gap. That is the model's
    whole catalogue, unless the model was trained with days held out."""
    users, hists = histories(train, item_ids)
    # A listener who has played only tracks the model does not know gets an empty list, as in the service.
    ranked = pad(rank(model, item_ids, users, hists), np.unique(train["uid"]))
    num_items = len(np.unique(train["item"]))
    metrics = evaluate(ranked, build_targets(test), num_items)
    # The same lists scored against organic plays only, then against plays that came from recommendations.
    organic = is_organic(test)
    for name, part in (("organic", test[organic]), ("recommended", test[~organic])):
        if len(part):
            metrics.update({f"{name}.{key}": value for key, value in evaluate(ranked, build_targets(part), num_items).items()
                            if not key.startswith("coverage")})
    path.write_text("".join(f"{name} {value:.10f}\n" for name, value in metrics.items()))
    return metrics


def read_vectors(path: Path) -> tuple[np.ndarray, np.ndarray]:
    header = np.fromfile(path, HEADER, count=1)[0]
    if header["magic"] != MAGIC:
        raise ValueError(f"{path} is not an Encore vector file")
    count, dim = int(header["count"]), int(header["dim"])
    ids = np.fromfile(path, "<u4", count, offset=HEADER.itemsize)
    vectors = np.fromfile(path, "<f4", count * dim, offset=HEADER.itemsize + 4 * count)
    return ids, vectors.reshape(count, dim)


def export_encoder(model: SequenceEncoder, path: Path) -> None:
    example = torch.zeros(1, model.length, dtype=torch.long)
    example[0, -1] = 1
    # The TorchScript exporter works on PyTorch 2.5 through 2.16 but is deprecated. If a
    # later release drops it, replace the two keyword lines below with
    # dynamo=True, dynamic_shapes={"history": {0: torch.export.Dim("batch")}}.
    torch.onnx.export(model.eval(), (example,), str(path), input_names=["history"],
                      output_names=["taste"], opset_version=17, dynamo=False,
                      dynamic_axes={"history": {0: "batch"}, "taste": {0: "batch"}})


def parity(model: SequenceEncoder, onnx_path: Path, windows: np.ndarray) -> float:
    """Largest difference between PyTorch and ONNX Runtime taste vectors."""
    import onnxruntime

    session = onnxruntime.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    exported = session.run(["taste"], {"history": windows})[0]
    with torch.no_grad():
        expected = model.eval()(torch.from_numpy(windows)).numpy()
    return float(np.abs(exported - expected).max())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/retrieval.pt"))
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    parser.add_argument("--events", type=Path, help="event file; also writes sample_tastes.bin")
    args = parser.parse_args()

    model, item_ids = load_checkpoint(args.checkpoint)
    args.out.mkdir(parents=True, exist_ok=True)
    write_track_vectors(args.out / "track_vectors.bin", model, item_ids)
    export_encoder(model, args.out / "user_encoder.onnx")

    rng = np.random.default_rng(0)
    windows = rng.integers(0, len(item_ids) + 1, (64, model.length))
    windows[:, -1] = np.maximum(windows[:, -1], 1)
    gap = parity(model, args.out / "user_encoder.onnx", windows)
    print(f"PyTorch and ONNX Runtime agree within {gap:.2e}")
    if gap > 1e-4:
        raise SystemExit("exported encoder does not match the trained model")
    print(f"wrote {args.out / 'user_encoder.onnx'} and {args.out / 'track_vectors.bin'}")
    if args.events:
        split = temporal_split(positive_listens(read_events(args.events)))
        write_sample_tastes(args.out / "sample_tastes.bin", model, item_ids, split.train)
        write_offline_metrics(args.out / "offline_metrics.txt", model, item_ids, split.train, split.test)
        print(f"wrote {args.out / 'sample_tastes.bin'} and {args.out / 'offline_metrics.txt'}")


if __name__ == "__main__":
    main()
