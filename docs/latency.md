# Latency

## Engine in process, Kaggle CPU

- Machine: Linux amd64, 4 processors
- JVM: OpenJDK 64-Bit Server VM 21.0.13.1, max heap 12,288 MB, collector: G1 Young Generation, G1 Concurrent GC, G1 Old Generation
- Path measured: the engine inside the load generator's JVM (history, model, index, ranker); no HTTP
- Catalogue: 618,162 tracks; 9,208 listeners with history; 47,552,041 events applied before the run
- Ranker: 129 trees over 500 candidates; index search width 1000
- Load: open loop from 32 threads; 10% of requests are events; each rate held for 20 s after a 10 s warm-up

| Target req/s | Achieved | p50 ms | p90 ms | p99 ms | p99.9 ms | Max ms | Events p99 ms | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | 100 | 5.89 | 6.38 | 7.92 | 9.40 | 10.36 | 0.13 | 0 |
| 200 | 200 | 6.13 | 7.20 | 8.72 | 13.12 | 24.08 | 0.46 | 0 |
| 400 | 400 | 7.32 | 8.88 | 20.63 | 41.22 | 57.38 | 3.00 | 0 |
| 800 | 515 | 5582.62 | 9990.83 | 10963.91 | 11064.57 | 11123.29 | 11131.68 | 0 |
| 1,600 | 516 | 13589.54 | 24494.74 | 26893.88 | 27111.98 | 27128.76 | 27044.87 | 11,332 |

Latency is for recommendation requests and runs from the moment each request was due, so time
spent queued behind slower requests counts. A row where the achieved rate falls short of the
target is past what the system can hold. Errors include requests abandoned in such a row.

| Collector | Collections during the measured runs | Time ms |
| --- | --- | --- |
| G1 Young Generation | 8 | 75 |
| G1 Concurrent GC | 4 | 12 |
| G1 Old Generation | 0 | 0 |

### Where a request's time goes, at 100 requests a second

From 1,800 Flight Recorder events, one per request.

| Stage | Mean µs | p99 µs | Share of the time |
| --- | --- | --- | --- |
| Copy the listener's history | 70 | 176 | 1% |
| Run the model | 2,001 | 2,761 | 34% |
| Search the index | 1,469 | 2,908 | 25% |
| Read candidate features | 584 | 806 | 10% |
| Score candidates and pick | 1,785 | 2,476 | 30% |
