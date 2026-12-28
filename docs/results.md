# Results

Every headline number, where it comes from, and its value. A number is filled in only
from a run on the real dataset; figures from generated data stay out of this table,
because they say nothing about real listeners.

| Number | Report that states it | Command | Value |
| --- | --- | --- | --- |
| MostPop and ItemKNN NDCG@10 (published: 0.0186 and 0.0781) | `docs/baselines.md` | `python -m encore_py.baselines.run` | not yet run |
| Retrieval model Recall@100 (published SASRec: 0.1026) | training output | `python -m encore_py.retrieval.train --final` | not yet run |
| Index recall@10, mean and p99 search time, against hnswlib | `docs/index-benchmark.md` | `IndexReport`, `encore_py.index_reference` | not yet run |
| Java replay against Python, largest difference | `docs/replay-results.md` | `ReplayReport` | not yet run |
| Events replayed, and whether two replays were identical | `docs/replay-results.md` | `ReplayReport` | not yet run |
| NDCG@10, retrieval alone and with the ranker | `docs/ranker-results.md` | `RankerReport` | not yet run |
| NDCG@10 on organic and on recommended plays | `docs/bias.md` | `python -m encore_py.eval.bias` | not yet run |
| p50, p99, p99.9 and the highest request rate held | `docs/latency.md` | `LoadTest` | not yet run |

State the machine beside every latency figure; `LoadTest` and `IndexReport` print it.

## Resume bullets

Fill each letter from the table above once the run exists.

- Built a two-stage music recommender (transformer retrieval, LightGBM ranker) on 46M
  listening events, reaching NDCG@10 of **A** against a published ItemKNN baseline of 0.0781.
- Wrote an HNSW vector index in Java over 934K tracks: recall@10 of **B** at **C** µs p99,
  within **D**% of hnswlib.
- Served recommendations from Java (ONNX Runtime, Spring Boot) at **E** ms p99 and **F**
  requests a second, measured open loop.
- Verified accuracy by replaying **G** million events through the serving path in time
  order: Java and Python metrics agree within **H**%, and replays are identical.
- Trained the ranker only on features the service logged, audited against the event
  log for future leaks; Java tree scores match LightGBM exactly.
- Measured recommender feedback bias: NDCG@10 differs by **I**% between organic and
  recommendation-driven plays.

## On generated data

These show that the pipeline works end to end; they are not results. Measured in a
2-core cloud build machine.

| What | Figure |
| --- | --- |
| Java replay against Python (2M events) | equal to ten decimals on all metrics |
| Ranker lift in NDCG@10 (2M events, properly trained retrieval model) | 0.2403 to 0.2848 |
| Java tree scores against LightGBM (20,000 candidates) | no difference |
| Logged features recomputed from older events (20,000 values) | none differ |
| Engine under load (10,000 tracks, 500 candidates) | 1,600 requests a second at p99 32 ms |
