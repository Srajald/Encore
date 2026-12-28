# Index benchmark

- Vectors: 934,057 of length 64 (synthetic clustered vectors)
- Queries: 1,000, top 10 each, one thread
- Index: M = 16, efConstruction = 200, built in 625.9 s on one thread, 374.1 MB on disk
- Exact search for comparison: 72862 µs per query
- Machine: 2 cores, amd64, Java 21.0.13.1

| Dot product | ef | Recall@10 | Mean µs | p50 µs | p99 µs |
| --- | --- | --- | --- | --- | --- |
| plain loop | 10 | 0.9937 | 57.0 | 55.1 | 105.9 |
| plain loop | 20 | 0.9967 | 104.0 | 102.5 | 161.4 |
| plain loop | 40 | 0.9968 | 153.1 | 152.5 | 231.1 |
| plain loop | 80 | 0.9979 | 267.4 | 254.0 | 430.6 |
| plain loop | 160 | 0.9986 | 524.1 | 527.6 | 782.6 |
| plain loop | 320 | 0.9992 | 996.1 | 1000.5 | 1352.3 |
| Vector API | 10 | 0.9937 | 28.5 | 24.5 | 80.8 |
| Vector API | 20 | 0.9967 | 45.4 | 42.8 | 96.6 |
| Vector API | 40 | 0.9968 | 74.5 | 70.7 | 138.0 |
| Vector API | 80 | 0.9979 | 126.2 | 119.6 | 216.0 |
| Vector API | 160 | 0.9986 | 238.7 | 238.5 | 353.0 |
| Vector API | 320 | 0.9992 | 544.9 | 544.9 | 739.8 |
