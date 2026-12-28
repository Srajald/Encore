"""Ranking metrics, defined exactly as in the Yambda benchmark so results are comparable."""

from dataclasses import dataclass

import numpy as np

from encore_py.constants import KS


@dataclass(frozen=True)
class Targets:
    user_ids: np.ndarray       # sorted, unique
    items: list[np.ndarray]    # per listener; repeat plays are kept, as in the benchmark


@dataclass(frozen=True)
class Ranked:
    user_ids: np.ndarray       # sorted, unique
    items: np.ndarray          # [listeners, list width], best first; -1 pads a short list


def build_targets(events: np.ndarray) -> Targets:
    order = np.argsort(events["uid"], kind="stable")
    uids, items = events["uid"][order], events["item"][order]
    users, starts = np.unique(uids, return_index=True)
    return Targets(users, np.split(items, starts[1:]))


def pad(ranked: Ranked, users: np.ndarray) -> Ranked:
    """The same lists over a wider set of listeners; those without a list get an empty one.
    `users` must be sorted, unique and include every listener already ranked."""
    lists = np.full((len(users), ranked.items.shape[1]), -1, np.int64)
    lists[np.searchsorted(users, ranked.user_ids)] = ranked.items
    return Ranked(users, lists)


def evaluate(ranked: Ranked, targets: Targets, num_items: int, ks: tuple[int, ...] = KS) -> dict[str, float]:
    """Recall and NDCG are averaged over listeners with targets. Recall divides by
    min(targets, k). Coverage counts distinct tracks shown to all ranked listeners."""
    if not np.isin(targets.user_ids, ranked.user_ids).all():
        raise ValueError("every target listener needs a ranked list")
    rows = np.searchsorted(ranked.user_ids, targets.user_ids)

    width = ranked.items.shape[1]
    discounts = 1.0 / np.log2(np.arange(2, width + 2))
    ideal = np.cumsum(discounts)
    recall = dict.fromkeys(ks, 0.0)
    ndcg = dict.fromkeys(ks, 0.0)

    for row, wanted in zip(rows, targets.items):
        hits = np.isin(ranked.items[row], wanted)
        for k in ks:
            best = min(len(wanted), k, width)
            recall[k] += hits[:k].sum() / min(len(wanted), k)
            ndcg[k] += (hits[:k] * discounts[:k]).sum() / ideal[best - 1]

    n = len(targets.user_ids)
    result = {}
    for k in ks:
        shown = ranked.items[:, :k]
        result[f"ndcg@{k}"] = ndcg[k] / n
        result[f"recall@{k}"] = recall[k] / n
        result[f"coverage@{k}"] = np.unique(shown[shown >= 0]).size / num_items
    return result
