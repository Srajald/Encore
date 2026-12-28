"""Scores the baselines on the test day and writes a report.

Decay settings are chosen on a validation day (the day before the test gap),
then each model is refitted on all training data and scored once on the test day."""

import argparse
import time
from pathlib import Path

import numpy as np

from encore_py.baselines import itemknn, popularity
from encore_py.constants import VAL_SIZE
from encore_py.data.eventfile import positive_listens, read_events
from encore_py.data.split import temporal_split
from encore_py.eval.metrics import build_targets, evaluate

# Decay grids from the Yambda benchmark for the 50M listens data.
POP_HOURS = (0.5, 1, 2, 3, 6, 12, 24)
KNN_HOURS = (0, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.256, 0.5, 1.0, 2.0)

# NDCG@10, Recall@10, Recall@100 for Yambda-50M Listen+ (arXiv 2505.22238).
PUBLISHED = {
    "MostPop": (0.0186, 0.0064, 0.0321),
    "ItemKNN": (0.0781, 0.0373, 0.1297),
}


def choose_hours(model, positives: np.ndarray, grid) -> float:
    if len(grid) == 1:
        return grid[0]
    split = temporal_split(positives, val_size=VAL_SIZE)
    targets = build_targets(split.val)
    num_items = np.unique(split.train["item"]).size
    best, best_score = grid[0], -1.0
    for hours in grid:
        started = time.time()
        ranked = model.rank(split.train, hours, users=targets.user_ids)
        score = evaluate(ranked, targets, num_items)["ndcg@100"]
        print(f"  validation hours={hours:g} ndcg@100={score:.4f} ({time.time() - started:.0f}s)", flush=True)
        if score > best_score:
            best, best_score = hours, score
    return best


def run(events_path: Path, knn_hours=KNN_HOURS, pop_hours=POP_HOURS) -> tuple[list[dict], dict]:
    events = read_events(events_path)
    positives = positive_listens(events)
    split = temporal_split(positives)
    targets = build_targets(split.test)
    num_items = np.unique(split.train["item"]).size
    stats = {
        "events": len(events), "positive listens": len(positives),
        "train listens": len(split.train), "test listens": len(split.test),
        "train listeners": np.unique(split.train["uid"]).size,
        "test listeners": len(targets.user_ids), "train tracks": num_items,
    }
    for name, value in stats.items():
        print(f"{name}: {value:,}", flush=True)

    plans = [("MostPop", popularity, (0,)), ("DecayPop", popularity, pop_hours), ("ItemKNN", itemknn, knn_hours)]
    rows = []
    for name, model, grid in plans:
        print(name, flush=True)
        hours = choose_hours(model, positives, grid)
        metrics = evaluate(model.rank(split.train, hours), targets, num_items)
        print(f"  test hours={hours:g} " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()), flush=True)
        rows.append({"model": name, "hours": hours, **metrics})
    return rows, stats


def report(rows: list[dict], stats: dict) -> str:
    lines = [
        "# Baselines on Yambda-50M",
        "",
        "Positive listens only (at least half the track played). Train is everything up to",
        "30 minutes before the last day; test is the last day. Published figures are from the",
        "Yambda paper (arXiv 2505.22238).",
        "",
        "| Model | Decay hours | NDCG@10 | Recall@10 | Recall@100 | Coverage@100 | Published NDCG@10 | Published Recall@10 | Published Recall@100 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        published = PUBLISHED.get(row["model"])
        cells = [row["model"], f"{row['hours']:g}", f"{row['ndcg@10']:.4f}", f"{row['recall@10']:.4f}",
                 f"{row['recall@100']:.4f}", f"{row['coverage@100']:.4f}"]
        cells += [f"{value:.4f}" for value in published] if published else ["", "", ""]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Data", ""]
    lines += [f"- {name}: {value:,}" for name, value in stats.items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, default=Path("data/events.bin"))
    parser.add_argument("--out", type=Path, default=Path("docs/baselines.md"))
    parser.add_argument("--knn-hours", type=float, nargs="+", default=KNN_HOURS,
                        help="ItemKNN decay values to try; pass one value to skip the search")
    args = parser.parse_args()
    rows, stats = run(args.events, knn_hours=tuple(args.knn_hours))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report(rows, stats))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
