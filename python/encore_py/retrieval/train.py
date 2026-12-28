"""Trains the retrieval model on positive listens.

Without --final it trains on data before the validation day and reports
validation metrics; use that mode to choose settings. With --final it trains on
everything before the test gap and reports test metrics once.

--holdout-days N keeps the last N days before the test gap out of training
instead of one. The ranker is trained on what the service logs over those days,
and the model that produces its candidates must not have seen them.

--organic-only trains on plays the listener chose themselves and leaves out those
that came from recommendations. The bias study compares it with a model trained on
every play."""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from encore_py.constants import VAL_SIZE
from encore_py.data.eventfile import is_organic, positive_listens, read_events
from encore_py.data.split import temporal_split
from encore_py.eval.metrics import Ranked, build_targets, evaluate, pad
from encore_py.retrieval.model import SequenceEncoder
from encore_py.retrieval.sequences import WindowSampler, histories, last_window


@dataclass
class Config:
    dim: int = 64
    length: int = 200
    layers: int = 2
    heads: int = 2
    dropout: float = 0.1
    batch: int = 128
    negatives: int = 2048
    lr: float = 1e-3
    steps: int = 20_000
    seed: int = 0


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def next_play_loss(model: SequenceEncoder, inputs: torch.Tensor, targets: torch.Tensor,
                   negatives: int) -> torch.Tensor:
    """Sampled softmax: the track played next against uniformly drawn tracks,
    shared by every position in the batch."""
    keep = (inputs != 0) & (targets != 0)
    hidden, target = model.hidden(inputs)[keep], targets[keep]
    table = model.items.weight
    drawn = torch.randint(1, table.shape[0], (negatives,), device=hidden.device)
    positive = (hidden * table[target]).sum(-1, keepdim=True)
    negative = (hidden @ table[drawn].T).masked_fill(drawn[None, :] == target[:, None], -1e9)
    logits = torch.cat([positive, negative], dim=1)
    return F.cross_entropy(logits, torch.zeros(len(target), dtype=torch.long, device=hidden.device))


@torch.no_grad()
def rank(model: SequenceEncoder, item_ids: np.ndarray, users: np.ndarray, hists: list[np.ndarray],
         n: int = 100, batch: int = 64) -> Ranked:
    """Exact search: scores every catalogue track for each listener."""
    model.eval()
    device = model.items.weight.device
    tracks = model.items.weight[1:]
    windows = torch.from_numpy(np.stack([last_window(h, model.length) for h in hists]))
    top = [(model(windows[i:i + batch].to(device)) @ tracks.T).topk(min(n, len(item_ids))).indices.cpu()
           for i in range(0, len(windows), batch)]
    return Ranked(users, item_ids[torch.cat(top).numpy()].astype(np.int64))


def train(positives: np.ndarray, config: Config, final: bool = False, device: str | None = None,
          log_every: int = 500, holdout_days: int = 1,
          organic_only: bool = False) -> tuple[SequenceEncoder, np.ndarray, dict[str, float]]:
    device = device or pick_device()
    split = temporal_split(positives, val_size=0 if final else holdout_days * VAL_SIZE)
    fit = split.train[is_organic(split.train)] if organic_only else split.train
    item_ids = np.unique(fit["item"])
    users, hists = histories(fit, item_ids)

    torch.manual_seed(config.seed)
    model = SequenceEncoder(len(item_ids), config.dim, config.length, config.layers, config.heads,
                            config.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    sampler = WindowSampler(hists, config.length, config.seed)
    print(f"{len(users):,} listeners, {len(item_ids):,} tracks, device {device}", flush=True)

    for step in range(1, config.steps + 1):
        model.train()
        inputs, targets = (torch.from_numpy(a).to(device) for a in sampler.batch(config.batch))
        loss = next_play_loss(model, inputs, targets, config.negatives)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % log_every == 0 or step == config.steps:
            print(f"step {step:,} loss {loss.item():.4f}", flush=True)

    # Coverage needs every listener ranked; validation only needs those with targets.
    targets = build_targets(split.test if final else split.val)
    keep = np.ones(len(users), bool) if final else np.isin(users, targets.user_ids)
    ranked = rank(model, item_ids, users[keep], [h for h, k in zip(hists, keep) if k])
    # A listener with nothing in the training plays (possible with organic_only) gets an empty list.
    ranked = pad(ranked, np.union1d(ranked.user_ids, targets.user_ids))
    return model, item_ids, evaluate(ranked, targets, len(item_ids))


def save_checkpoint(path: Path, model: SequenceEncoder, item_ids: np.ndarray, config: Config,
                    organic_only: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(config), "item_ids": torch.from_numpy(item_ids.astype(np.int64)),
                "organic_only": organic_only, "state": model.state_dict()}, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, default=Path("data/events.bin"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/retrieval.pt"))
    parser.add_argument("--final", action="store_true", help="train up to the test gap and score the test day")
    parser.add_argument("--holdout-days", type=int, default=1,
                        help="days before the test gap kept out of training (ignored with --final)")
    parser.add_argument("--organic-only", action="store_true",
                        help="train on organic plays only, leaving out recommendation-driven ones")
    parser.add_argument("--device", default=None)
    for name, value in asdict(Config()).items():
        parser.add_argument(f"--{name}", type=type(value), default=value)
    args = parser.parse_args()

    config = Config(**{name: getattr(args, name) for name in asdict(Config())})
    positives = positive_listens(read_events(args.events))
    model, item_ids, metrics = train(positives, config, final=args.final, device=args.device,
                                     holdout_days=args.holdout_days, organic_only=args.organic_only)
    print(("test " if args.final else "validation ") + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
    save_checkpoint(args.out, model, item_ids, config, args.organic_only)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
