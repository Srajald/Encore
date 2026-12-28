"""Trains the ranker on the feature log the Java service wrote.

Every row is a candidate the service retrieved, with the features it computed
at that moment. The label is whether the listener then played the track. The
last logged day is held out: training stops when ranking on it stops improving,
and the report compares the ranker's order with retrieval order on that day."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from encore_py.data.eventfile import positive_listens, read_events
from encore_py.eval.metrics import Ranked, build_targets, evaluate
from encore_py.ranker.featurelog import FeatureLog, join_labels, read_feature_log
from encore_py.ranker.treefile import Tree, trees_of, write_ranker

LIST_WIDTH = 100
CHECK_ROWS = 20_000


@dataclass
class Settings:
    rounds: int = 500
    patience: int = 50
    learning_rate: float = 0.05
    leaves: int = 31
    min_leaf: int = 50
    seed: int = 0


@dataclass
class Trained:
    trees: list[Tree]
    booster: object
    report: dict


def requests_with_a_play(log: FeatureLog, labels: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Of the given rows, those in requests where at least one candidate was played, and each
    such request's size. A request with no played candidate teaches a ranking objective nothing."""
    request = np.asarray(log.rows["request"][rows])
    starts = np.flatnonzero(np.r_[True, request[1:] != request[:-1]])
    sizes = np.diff(np.r_[starts, len(request)])
    played = np.add.reduceat(labels[rows].astype(np.int64), starts) > 0
    return rows[np.repeat(played, sizes)], sizes[played]


def top_lists(log: FeatureLog, rows: np.ndarray, scores: np.ndarray | None) -> Ranked:
    """Each request's best `LIST_WIDTH` tracks: by score when given, else in retrieval order."""
    request = np.asarray(log.rows["request"][rows])
    track = np.asarray(log.rows["track"][rows]).astype(np.int64)
    starts = np.flatnonzero(np.r_[True, request[1:] != request[:-1]])
    lists = np.full((len(starts), LIST_WIDTH), -1, np.int64)
    for i, (lo, hi) in enumerate(zip(starts, np.r_[starts[1:], len(request)])):
        chosen = track[lo:hi]
        if scores is not None:
            chosen = chosen[np.argsort(-scores[lo:hi], kind="stable")]   # ties keep retrieval order
        lists[i, :min(LIST_WIDTH, hi - lo)] = chosen[:LIST_WIDTH]
    return Ranked(np.asarray(log.rows["uid"][rows])[starts], lists)


def train(log: FeatureLog, positives: np.ndarray, settings: Settings = Settings()) -> Trained:
    import lightgbm

    labels = join_labels(log, positives)
    ts = np.asarray(log.rows["ts"])
    days = np.unique(ts)
    if len(days) < 2:
        raise ValueError("the feature log needs at least two days: the last one is held out")
    held_out = np.flatnonzero(ts == days[-1])
    train_rows, train_sizes = requests_with_a_play(log, labels, np.flatnonzero(ts < days[-1]))
    val_rows, val_sizes = requests_with_a_play(log, labels, held_out)
    if not len(train_sizes) or not len(val_sizes):
        raise ValueError("no logged request has a candidate that was played")

    def dataset(rows, sizes, reference=None):
        return lightgbm.Dataset(np.asarray(log.rows["features"][rows]), labels[rows].astype(np.int32),
                                group=sizes, feature_name=log.names, reference=reference)

    params = {
        "objective": "lambdarank", "metric": "ndcg", "eval_at": [10],
        "learning_rate": settings.learning_rate, "num_leaves": settings.leaves,
        "min_data_in_leaf": settings.min_leaf,
        # The Java scorer walks plain "at most the threshold" splits, so no special routing for missing values.
        "use_missing": False,
        "seed": settings.seed, "deterministic": True, "force_row_wise": True, "verbose": -1,
    }
    train_set = dataset(train_rows, train_sizes)
    booster = lightgbm.train(params, train_set, settings.rounds, valid_sets=[dataset(val_rows, val_sizes, train_set)],
                             callbacks=[lightgbm.early_stopping(settings.patience, verbose=False)])
    # Keep only the trees up to the best round, so the exported file and `booster` agree.
    booster = lightgbm.Booster(model_str=booster.model_to_string(num_iteration=booster.best_iteration))

    # The held-out day in the benchmark's terms: every listener asked that day who went on to play something.
    lo, hi = np.searchsorted(positives["ts"], [days[-1], days[-1] + log.label_seconds])
    targets = build_targets(positives[lo:hi])
    retrieval = top_lists(log, held_out, None)
    asked = np.isin(targets.user_ids, retrieval.user_ids)
    targets = type(targets)(targets.user_ids[asked], [items for items, keep in zip(targets.items, asked) if keep])
    reranked = top_lists(log, held_out, booster.predict(np.asarray(log.rows["features"][held_out])))

    def metrics(ranked: Ranked) -> dict[str, float]:
        return {k: v for k, v in evaluate(ranked, targets, 1).items() if not k.startswith("coverage")}

    gain = booster.feature_importance("gain")
    report = {
        "rows": len(log.rows), "requests": int(log.rows["request"][-1]) + 1, "days": len(days),
        "played": int(labels.sum()), "train_requests": len(train_sizes), "val_requests": len(val_sizes),
        "trees": booster.num_trees(), "listeners": len(targets.user_ids),
        "retrieval": metrics(retrieval), "ranker": metrics(reranked),
        "importance": dict(sorted(zip(log.names, gain / max(gain.sum(), 1e-12)), key=lambda kv: -kv[1])),
    }
    return Trained(trees_of(booster), booster, report)


def markdown(report: dict) -> str:
    lines = [
        "# Ranker", "",
        f"- Feature log: {report['rows']:,} candidates in {report['requests']:,} requests over {report['days']} days",
        f"- Candidates the listener went on to play: {report['played']:,}",
        f"- Requests with at least one played candidate: {report['train_requests']:,} for training, "
        f"{report['val_requests']:,} on the held-out day",
        f"- Trees kept: {report['trees']:,}", "",
        "## Held-out day", "",
        f"The last logged day, scored like the benchmark over {report['listeners']:,} listeners "
        "who played something that day.", "",
        "| Metric | Retrieval order | Ranker order |", "| --- | --- | --- |",
    ]
    lines += [f"| {name} | {report['retrieval'][name]:.4f} | {value:.4f} |" for name, value in report["ranker"].items()]
    lines += ["", "## What the ranker uses", "", "Share of the total gain from splits on each feature.", "",
              "| Feature | Share |", "| --- | --- |"]
    lines += [f"| {name} | {share:.1%} |" for name, share in report["importance"].items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=Path("artifacts/features.bin"))
    parser.add_argument("--events", type=Path, default=Path("data/events.bin"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/ranker.bin"))
    parser.add_argument("--report", type=Path, help="where to write the report as Markdown")
    for name, value in vars(Settings()).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    args = parser.parse_args()

    log = read_feature_log(args.log)
    settings = Settings(**{name: getattr(args, name) for name in vars(Settings())})
    trained = train(log, positive_listens(read_events(args.events)), settings)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_ranker(args.out, log.names, trained.trees)
    # LightGBM's own scores for the first rows of the log; the Java scorer has to reproduce them.
    check = trained.booster.predict(np.asarray(log.rows["features"][:CHECK_ROWS]))
    check.astype("<f8").tofile(args.out.with_name(args.out.stem + "_scores.bin"))

    text = markdown(trained.report)
    print(text)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
