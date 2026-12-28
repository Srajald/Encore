"""Runs hnswlib, the reference C++ HNSW library, on the same vectors, queries
and parameters as the Java index report, so the two tables can be compared.

Needs `pip install hnswlib`. Latency is the mean over one single-threaded
batch call, which keeps Python's per-call overhead out of the number."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from encore_py.retrieval.export import read_vectors

M = 16
EF_CONSTRUCTION = 200
K = 10
EF_VALUES = (10, 20, 40, 80, 160, 320)


def exact_top(vectors: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    top = np.empty((len(queries), k), np.int64)
    for start in range(0, len(queries), 64):
        scores = queries[start:start + 64] @ vectors.T
        top[start:start + 64] = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    return top


def main() -> None:
    import hnswlib

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vectors", type=Path, default=Path("artifacts/track_vectors.bin"))
    parser.add_argument("--queries", type=Path, default=Path("artifacts/sample_tastes.bin"))
    parser.add_argument("--out", type=Path, help="Markdown file to write")
    parser.add_argument("--json", type=Path, help="the same figures as JSON, for the demo page")
    args = parser.parse_args()

    _, vectors = read_vectors(args.vectors)
    _, queries = read_vectors(args.queries)
    truth = exact_top(vectors, queries, K)

    index = hnswlib.Index(space="ip", dim=vectors.shape[1])
    index.init_index(max_elements=len(vectors), M=M, ef_construction=EF_CONSTRUCTION, random_seed=42)
    index.set_num_threads(1)
    started = time.perf_counter()
    index.add_items(vectors, np.arange(len(vectors)))
    build_seconds = time.perf_counter() - started

    lines = [
        "# Index benchmark: hnswlib reference",
        "",
        f"- Vectors: {len(vectors):,} of length {vectors.shape[1]} ({args.vectors})",
        f"- Queries: {len(queries):,}, top {K} each, one thread",
        f"- Index: M = {M}, efConstruction = {EF_CONSTRUCTION}, built in {build_seconds:.1f} s on one thread",
        "",
        "| ef | Recall@10 | Mean µs |",
        "| --- | --- | --- |",
    ]
    curve = []
    for ef in EF_VALUES:
        index.set_ef(ef)
        index.knn_query(queries, k=K)
        started = time.perf_counter()
        found, _ = index.knn_query(queries, k=K)
        micros = (time.perf_counter() - started) * 1e6 / len(queries)
        hits = sum(len(set(a) & set(b)) for a, b in zip(found.tolist(), truth.tolist()))
        lines.append(f"| {ef} | {hits / truth.size:.4f} | {micros:.1f} |")
        curve.append({"ef": ef, "recall": hits / truth.size, "meanMicros": micros})

    report = "\n".join(lines) + "\n"
    print(report, end="")
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"vectors": len(vectors), "queries": len(queries), "curve": curve}))


if __name__ == "__main__":
    main()
