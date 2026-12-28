"""Measures what recommendation-driven plays do to the results.

Yambda marks each play as organic (the listener chose it) or not (it came from
the service's own recommendations). A model trained on every play can score
well just by predicting what the old recommender pushed. This report shows how
much of each score is that, in two ways:

- every model's test-day lists are scored three times: against all plays,
  against organic plays only, and against recommendation-driven plays only;
- every model is fitted twice: on all training plays, and on organic ones only.

The baselines are fitted here. The retrieval model is read from checkpoints,
one trained normally and one with `retrieval.train --organic-only`; without
them the report covers the baselines alone."""

import argparse
import json
from pathlib import Path

import numpy as np

from encore_py.baselines import itemknn, popularity
from encore_py.baselines.run import KNN_HOURS, choose_hours
from encore_py.data.eventfile import is_organic, positive_listens, read_events
from encore_py.data.split import temporal_split
from encore_py.eval.metrics import Ranked, build_targets, evaluate, pad

SLICES = ("all", "organic", "recommended")
TOP_SHARE = 0.01


def by_source(plays: np.ndarray) -> dict[str, np.ndarray]:
    organic = is_organic(plays)
    return {"all": plays, "organic": plays[organic], "recommended": plays[~organic]}


def hit_tracks(train: np.ndarray, share: float = TOP_SHARE) -> np.ndarray:
    """The most-played `share` of the tracks in train, as sorted ids."""
    tracks, counts = np.unique(train["item"], return_counts=True)
    keep = max(1, int(round(len(tracks) * share)))
    return np.sort(tracks[np.argsort(-counts, kind="stable")[:keep]])


def score(ranked: Ranked, test: np.ndarray, everyone: np.ndarray, num_items: int, hits: np.ndarray) -> dict:
    """One model's lists against each kind of play, and how much of its top ten is hit tracks."""
    ranked = pad(ranked, everyone)
    row = {}
    for name, plays in by_source(test).items():
        if len(plays):
            metrics = evaluate(ranked, build_targets(plays), num_items)
            row[name] = {key: metrics[key] for key in ("ndcg@10", "recall@100")}
    top = ranked.items[:, :10]
    row["hit_share"] = float(np.isin(top[top >= 0], hits).mean()) if (top >= 0).any() else 0.0
    return row


def retrieval_lists(checkpoint: Path, train: np.ndarray) -> Ranked:
    from encore_py.retrieval.export import load_checkpoint
    from encore_py.retrieval.sequences import histories
    from encore_py.retrieval.train import rank
    import torch

    model, item_ids = load_checkpoint(checkpoint)
    # A model trained on organic plays is given organic plays as its history too.
    if torch.load(checkpoint, map_location="cpu", weights_only=True).get("organic_only", False):
        train = train[is_organic(train)]
    users, hists = histories(train, item_ids)
    return rank(model, item_ids, users, hists)


def run(events_path: Path, knn_hours=KNN_HOURS, model_all: Path | None = None,
        model_organic: Path | None = None) -> tuple[list[dict], dict]:
    positives = positive_listens(read_events(events_path))
    split = temporal_split(positives)
    train, test = by_source(split.train), by_source(split.test)
    everyone = np.unique(split.train["uid"])
    num_items = np.unique(split.train["item"]).size
    hits = hit_tracks(split.train)

    facts = {
        "train": {name: len(plays) for name, plays in train.items()},
        "test": {name: len(plays) for name, plays in test.items()},
        "listeners": {name: np.unique(plays["uid"]).size for name, plays in test.items()},
        # How much of each kind of play goes to the most-played 1% of tracks.
        "on_hits": {name: float(np.isin(plays["item"], hits).mean()) if len(plays) else 0.0
                    for name, plays in test.items()},
        "hit_tracks": len(hits),
    }

    print("ItemKNN: choosing the decay on the validation day", flush=True)
    hours = choose_hours(itemknn, positives, tuple(knn_hours))
    rows = []
    for trained_on in ("all", "organic"):
        fit = train[trained_on]
        for model, ranked in (("MostPop", lambda: popularity.rank(fit, 0)),
                              ("ItemKNN", lambda: itemknn.rank(fit, hours))):
            print(f"{model}, trained on {trained_on} plays", flush=True)
            rows.append({"model": model, "trained_on": trained_on,
                         **score(ranked(), split.test, everyone, num_items, hits)})
    for trained_on, checkpoint in (("all", model_all), ("organic", model_organic)):
        if checkpoint is not None and Path(checkpoint).exists():
            print(f"Retrieval model {checkpoint}", flush=True)
            rows.append({"model": "Retrieval model", "trained_on": trained_on,
                         **score(retrieval_lists(checkpoint, split.train), split.test, everyone, num_items, hits)})
    rows.sort(key=lambda row: ("MostPop", "ItemKNN", "Retrieval model").index(row["model"]))
    return rows, facts


def report(rows: list[dict], facts: dict) -> str:
    train, test = facts["train"], facts["test"]

    def share(part: dict, name: str) -> str:
        return f"{part[name] / max(part['all'], 1):.1%}"

    lines = [
        "# Bias study", "",
        "Yambda marks each play as organic (the listener chose it) or as coming from the",
        "service's recommendations. This report scores every model against each kind of play,",
        "and compares fitting on all plays with fitting on organic plays only.", "",
        "Method: positive listens only; fitted on everything up to 30 minutes before the last",
        "day; scored on the last day. The lists are the same in every column; only the plays",
        "they are scored against change.", "",
        "## The data", "",
        "| | All plays | Organic | Recommended |", "| --- | --- | --- | --- |",
        f"| Training plays | {train['all']:,} | {train['organic']:,} ({share(train, 'organic')}) "
        f"| {train['recommended']:,} ({share(train, 'recommended')}) |",
        f"| Test-day plays | {test['all']:,} | {test['organic']:,} ({share(test, 'organic')}) "
        f"| {test['recommended']:,} ({share(test, 'recommended')}) |",
        "| Test-day listeners | " + " | ".join(f"{facts['listeners'][name]:,}" for name in SLICES) + " |",
        f"| Share of test-day plays on the {facts['hit_tracks']:,} most-played tracks (top {TOP_SHARE:.0%}) | "
        + " | ".join(f"{facts['on_hits'][name]:.1%}" for name in SLICES) + " |",
    ]
    for metric, title in (("ndcg@10", "NDCG@10"), ("recall@100", "Recall@100")):
        lines += ["", f"## {title} by kind of play", "",
                  "| Model | Fitted on | All plays | Organic | Recommended |", "| --- | --- | --- | --- | --- |"]
        for row in rows:
            cells = [f"{row[name][metric]:.4f}" if name in row else "" for name in SLICES]
            lines.append(f"| {row['model']} | {row['trained_on']} plays | " + " | ".join(cells) + " |")
    lines += ["", "## How much of each top ten is hit tracks", "",
              f"Share of top-ten places taken by the {facts['hit_tracks']:,} most-played tracks.", "",
              "| Model | Fitted on | Share |", "| --- | --- | --- |"]
    lines += [f"| {row['model']} | {row['trained_on']} plays | {row['hit_share']:.1%} |" for row in rows]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, default=Path("data/events.bin"))
    parser.add_argument("--out", type=Path, default=Path("docs/bias.md"))
    parser.add_argument("--model-all", type=Path, default=Path("artifacts/retrieval.pt"),
                        help="checkpoint trained with --final on all plays; skipped if the file is missing")
    parser.add_argument("--model-organic", type=Path, default=Path("artifacts/retrieval-organic.pt"),
                        help="checkpoint trained with --final --organic-only; skipped if the file is missing")
    parser.add_argument("--knn-hours", type=float, nargs="+", default=KNN_HOURS,
                        help="ItemKNN decay values to try; pass one value to skip the search")
    parser.add_argument("--json", type=Path, help="the same figures as JSON, for the demo page")
    args = parser.parse_args()
    rows, facts = run(args.events, args.knn_hours, args.model_all, args.model_organic)
    text = report(rows, facts)
    print(text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"rows": rows, "facts": facts}))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
