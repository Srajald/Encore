# Index benchmark

- Vectors: 629,298 of length 64 (artifacts/track_vectors.bin, queries from artifacts/sample_tastes.bin)
- Queries: 1,000, top 10 each, one thread
- Index: M = 16, efConstruction = 200, built in 322.0 s on one thread, 252.1 MB on disk
- Exact search for comparison: 44881 µs per query
- Machine: 4 cores, amd64, Java 21.0.13.1

| Dot product | ef | Recall@10 | Mean µs | p50 µs | p99 µs |
| --- | --- | --- | --- | --- | --- |
| plain loop | 10 | 0.3578 | 35.2 | 33.6 | 73.3 |
| plain loop | 20 | 0.4221 | 56.0 | 52.9 | 110.2 |
| plain loop | 40 | 0.4959 | 95.0 | 90.6 | 175.4 |
| plain loop | 80 | 0.5552 | 162.4 | 156.6 | 282.1 |
| plain loop | 160 | 0.5958 | 295.3 | 283.9 | 522.5 |
| plain loop | 320 | 0.6241 | 505.9 | 481.2 | 880.7 |
| Vector API | 10 | 0.3578 | 34.9 | 28.7 | 97.7 |
| Vector API | 20 | 0.4221 | 30.6 | 27.3 | 77.1 |
| Vector API | 40 | 0.4959 | 52.7 | 49.6 | 100.7 |
| Vector API | 80 | 0.5552 | 96.0 | 91.1 | 176.1 |
| Vector API | 160 | 0.5958 | 178.4 | 170.5 | 313.1 |
| Vector API | 320 | 0.6241 | 331.9 | 317.1 | 568.2 |

## hnswlib on the same vectors and queries

- Index: M = 16, efConstruction = 200, built in 148.8 s on one thread

| ef | Recall@10 | Mean µs |
| --- | --- | --- |
| 10 | 0.3560 | 13.6 |
| 20 | 0.4301 | 22.5 |
| 40 | 0.4947 | 39.0 |
| 80 | 0.5535 | 67.4 |
| 160 | 0.5950 | 124.0 |
| 320 | 0.6229 | 239.6 |

Both indexes find the same share of the true top ten at every search width (within 0.008),
so the low recall is a property of these vectors, not of this implementation. The likely
reason is that the search is by raw dot product over vectors of uneven length, which graph
indexes handle poorly; that has not been tested here. From width 40 up, search with the
Vector API takes about 1.4 times as long as hnswlib.
