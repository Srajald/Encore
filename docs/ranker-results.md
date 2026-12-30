# Ranker results

- Events: 47,790,449 (data/events.bin)
- Listeners ranked: 9,208; test-day plays scored: 157,695
- Ranker: 129 trees over 13 features, re-ordering 500 candidates from the HNSW index at search width 1000

## Lists frozen before the test day

The benchmark protocol: one list per listener, made 30 minutes before the test day.

| Metric | Retrieval alone | Retrieval + ranker | Change |
| --- | --- | --- | --- |
| ndcg@10 | 0.0291 | 0.1007 | +245.6% |
| recall@10 | 0.0292 | 0.0871 | +198.2% |
| coverage@10 | 0.0092 | 0.0213 | +132.4% |
| ndcg@100 | 0.0378 | 0.0838 | +121.5% |
| recall@100 | 0.0578 | 0.0887 | +53.4% |
| coverage@100 | 0.0458 | 0.0605 | +32.3% |

## Asked just before each play

Share of test-day plays found in the list. Frozen lists are the ones above; fresh lists
are made just before the play, from history and features current at that moment.

| Metric | Retrieval alone | Retrieval + ranker | Change |
| --- | --- | --- | --- |
| hit@10, frozen | 0.0118 | 0.0325 | +175.6% |
| hit@10, fresh | 0.0185 | 0.0419 | +126.5% |
| hit@100, frozen | 0.0533 | 0.0822 | +54.2% |
| hit@100, fresh | 0.0802 | 0.1098 | +36.9% |

## By kind of play

NDCG@10 of the frozen lists against the plays listeners chose themselves and against the
plays that came from recommendations.

| Plays scored against | Plays | Retrieval alone | Retrieval + ranker | Change |
| --- | --- | --- | --- | --- |
| All plays | 157,695 | 0.0291 | 0.1007 | +245.6% |
| Organic (the listener chose the track) | 73,766 | 0.0270 | 0.1259 | +366.0% |
| Recommended (the service suggested it) | 83,929 | 0.0175 | 0.0244 | +40.0% |

## Checks

- Java scores equal LightGBM's on 20,000 logged candidates (largest difference 0.0e+00): PASS
- Two replays with the ranker identical (166,903 requests each): PASS
