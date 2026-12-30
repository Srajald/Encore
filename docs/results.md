# Results

Measured on Yambda-50M: 47,790,449 events, of which 29,439,278 are positive listens
(at least half the track played), from 9,208 listeners over 629,298 tracks. The test
day has 157,695 positive listens by 4,599 listeners. All runs were made on Kaggle
(4 CPU cores, one T4 GPU) on 30 December 2026. Each report is in this folder.
The notebook that produced them is `notebooks/encore-kaggle.ipynb`.

The retrieval models were trained for 8,000 steps, not the planned 20,000.

## Accuracy

| Model | NDCG@10 | Recall@100 | Published NDCG@10 | Report |
| --- | --- | --- | --- | --- |
| MostPop | 0.0172 | 0.0327 | 0.0186 | `baselines.md` |
| ItemKNN | 0.0721 | 0.1104 | 0.0781 | `baselines.md` |
| Retrieval model alone, exact search | 0.0333 | 0.0843 | 0.0748 (SASRec) | `replay-results.md` |
| Retrieval model with the ranker | **0.1007** | 0.0887 | | `ranker-results.md` |

The two baselines come out about 8% below the published figures; the cause has not been
found, so they are close reproductions, not exact ones. The retrieval model alone is well
short of the published SASRec. The two-stage system is above every published figure
quoted here, mostly because the ranker recognises tracks a listener is replaying.

## Checks on the real data

| Check | Result | Report |
| --- | --- | --- |
| Java replay against the Python evaluation | all 14 metrics agree to four decimals (0.00%) | `replay-results.md` |
| Two replays of 47.8M events | identical lists over 166,903 requests | `replay-results.md` |
| Java tree scores against LightGBM | no difference on 20,000 candidates | `ranker-results.md` |
| Two replays with the ranker | identical over 166,903 requests | `ranker-results.md` |

## Index

629,298 vectors of length 64, 1,000 searches, one thread (`index-benchmark.md`).

| Search width | Recall@10, Encore | Recall@10, hnswlib | Mean µs, Encore | Mean µs, hnswlib |
| --- | --- | --- | --- | --- |
| 80 | 0.5552 | 0.5535 | 96 | 67 |
| 320 | 0.6241 | 0.6229 | 332 | 240 |

Recall matches hnswlib but is low for both, far from the 0.95 aimed for. It costs
accuracy: retrieval NDCG@10 falls from 0.0333 with exact search to 0.0288 through the index.

## Latency

The engine inside the load generator's JVM, 4 cores, 500 candidates, 129 trees, open loop
(`latency.md`). The HTTP service was not measured.

| Requests a second | p50 ms | p99 ms | p99.9 ms |
| --- | --- | --- | --- |
| 100 | 5.89 | 7.92 | 9.40 |
| 400 | 7.32 | 20.63 | 41.22 |

It saturates at about 515 requests a second. One request spends 2.0 ms in the model,
1.8 ms in the ranker, 1.5 ms in the index and 0.6 ms reading features.

## Organic against recommended plays

| | All plays | Organic | Recommended | Report |
| --- | --- | --- | --- | --- |
| Two-stage NDCG@10 | 0.1007 | 0.1259 | 0.0244 | `ranker-results.md` |
| Retrieval model fitted on all plays | 0.0333 | 0.0325 | 0.0186 | `bias.md` |
| Retrieval model fitted on organic plays | 0.0806 | 0.1082 | 0.0127 | `bias.md` |

Recommendations are about five times more accurate on plays listeners chose themselves.
Fitting the retrieval model on organic plays alone more than doubles its NDCG@10.
Recommended plays are no more concentrated on hit tracks than organic ones (35% each).

## Fresh against day-old lists

Asked just before each play, the ranked list held the next track 4.19% of the time,
against 3.25% for the list made before the day began (`ranker-results.md`).

## Resume bullets

- Built a two-stage music recommender (transformer retrieval, LightGBM ranker) on 47.8M
  listening events: NDCG@10 of 0.101 on the Yambda-50M benchmark, against 0.072 for my
  ItemKNN reproduction (0.078 published).
- Verified the serving path by replaying all 47.8M events through it in time order: 14
  metrics match the Python evaluation to four decimals, and repeat replays are identical.
- Wrote an HNSW vector index in Java over 629K tracks that matches hnswlib's recall at
  every search width, at about 1.4 times its search time.
- Trained the ranker only on features the service itself logged; its Java scorer reproduces
  LightGBM's scores exactly.
- Served recommendations at 7 ms median and 21 ms p99 at 400 requests a second on 4 cores,
  measured open loop.
- Measured feedback bias: recommendations are 5 times more accurate on plays listeners
  chose than on recommendation-driven plays (NDCG@10 0.126 against 0.024).

## Open points

- The baselines are about 8% under the published figures.
- The retrieval model was trained for 8,000 of 20,000 steps and is under the published SASRec.
- Index recall is low on these vectors, for hnswlib as well.
- Latency over HTTP and the G1 against ZGC comparison have not been run on real data.
- The feature audit's result was printed in the notebook and is not among the saved reports.
