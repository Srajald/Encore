"""Writes a trained LightGBM ranker to the flat file the Java service scores
from, and reads it back. Format: docs/ranker-file.md.

The file keeps LightGBM's own tree layout: per tree, the feature and threshold
of each inner node and its two children, where a child that is not negative is
another inner node and a negative one is leaf `~child`."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAGIC = b"ENCRNK01"


@dataclass(frozen=True)
class Tree:
    feature: np.ndarray     # int32, per inner node
    threshold: np.ndarray   # float64; go left when the feature is at most this
    left: np.ndarray        # int32
    right: np.ndarray       # int32
    leaf: np.ndarray        # float64, one more than there are inner nodes


def trees_of(booster) -> list[Tree]:
    """Takes the trees from LightGBM's text model, which prints every number with
    enough digits to read back exactly."""
    trees, block = [], None
    for line in booster.model_to_string().splitlines():
        if line.startswith("Tree=") or line.startswith("end of trees"):
            if block:
                trees.append(_tree(block))
            block = {} if line.startswith("Tree=") else None
        elif block is not None and "=" in line:
            key, value = line.split("=", 1)
            block[key] = value
    if len(trees) != booster.num_trees():
        raise ValueError("could not read every tree from the LightGBM model")
    return trees


def _tree(block: dict[str, str]) -> Tree:
    def numbers(key: str, kind) -> np.ndarray:
        return np.array(block.get(key, "").split(), dtype=kind)

    if int(block.get("num_cat", 0)) or int(block.get("is_linear", 0)):
        raise ValueError("only plain numerical trees can be exported")
    # Bit 0 marks a categorical split; bits 2 and 3 say how missing values are routed.
    # The Java scorer handles neither, so the ranker must be trained with use_missing=False.
    if (numbers("decision_type", np.int64) & 0b1101).any():
        raise ValueError("a split treats missing values specially; train with use_missing=False")
    tree = Tree(numbers("split_feature", np.int32), numbers("threshold", np.float64),
                numbers("left_child", np.int32), numbers("right_child", np.int32),
                numbers("leaf_value", np.float64))
    if len(tree.leaf) != int(block["num_leaves"]) or len(tree.feature) != len(tree.leaf) - 1:
        raise ValueError("unexpected tree layout in the LightGBM model")
    return tree


def write_ranker(path: Path, names: list[str], trees: list[Tree]) -> None:
    with open(path, "wb") as f:
        f.write(MAGIC)
        np.array([len(names), len(trees)], "<u4").tofile(f)
        for name in names:
            encoded = name.encode("utf-8")
            f.write(len(encoded).to_bytes(2, "little") + encoded)
        for tree in trees:
            np.array([len(tree.feature)], "<u4").tofile(f)
            tree.feature.astype("<i4").tofile(f)
            tree.threshold.astype("<f8").tofile(f)
            tree.left.astype("<i4").tofile(f)
            tree.right.astype("<i4").tofile(f)
            tree.leaf.astype("<f8").tofile(f)


def read_ranker(path: Path) -> tuple[list[str], list[Tree]]:
    data = Path(path).read_bytes()
    if data[:8] != MAGIC:
        raise ValueError(f"{path} is not an Encore ranker file")
    features, count = np.frombuffer(data, "<u4", 2, 8)
    at, names, trees = 16, [], []
    for _ in range(features):
        length = int.from_bytes(data[at:at + 2], "little")
        names.append(data[at + 2:at + 2 + length].decode("utf-8"))
        at += 2 + length

    def take(kind: str, n: int) -> np.ndarray:
        nonlocal at
        values = np.frombuffer(data, kind, n, at)
        at += values.nbytes
        return values

    for _ in range(count):
        n = int(take("<u4", 1)[0])
        trees.append(Tree(take("<i4", n), take("<f8", n), take("<i4", n), take("<i4", n), take("<f8", n + 1)))
    return names, trees


def score(trees: list[Tree], features: np.ndarray) -> np.ndarray:
    """Scores rows the way the Java service does: one tree at a time, summed in
    tree order. Slow; it exists to check the file against LightGBM."""
    rows = np.nan_to_num(np.asarray(features, np.float64), nan=0.0)
    total = np.zeros(len(rows))
    for tree in trees:
        if not len(tree.feature):
            total += tree.leaf[0]
            continue
        node = np.zeros(len(rows), np.int64)
        inner = np.ones(len(rows), bool)
        while inner.any():
            at = node[inner]
            goes_left = rows[inner, tree.feature[at]] <= tree.threshold[at]
            node[inner] = np.where(goes_left, tree.left[at], tree.right[at])
            inner = node >= 0
        total += tree.leaf[~node]
    return total
