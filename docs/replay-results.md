# Replay results

- Events: 47,790,449 (data/events.bin)
- Listeners ranked: 9,208; tracks in training: 629,298; test-day plays scored: 157,695

## Parity with the Python evaluation

Lists frozen 30 minutes before the test day, exact search on both sides.

| Metric | Python | Java replay | Difference |
| --- | --- | --- | --- |
| ndcg@10 | 0.0333 | 0.0333 | 0.00% |
| recall@10 | 0.0344 | 0.0344 | 0.00% |
| coverage@10 | 0.0122 | 0.0122 | 0.00% |
| ndcg@100 | 0.0512 | 0.0512 | 0.00% |
| recall@100 | 0.0843 | 0.0843 | 0.00% |
| coverage@100 | 0.0702 | 0.0702 | 0.00% |
| organic.ndcg@10 | 0.0325 | 0.0325 | 0.00% |
| organic.recall@10 | 0.0347 | 0.0347 | 0.00% |
| organic.ndcg@100 | 0.0523 | 0.0523 | 0.00% |
| organic.recall@100 | 0.0953 | 0.0953 | 0.00% |
| recommended.ndcg@10 | 0.0186 | 0.0186 | 0.00% |
| recommended.recall@10 | 0.0196 | 0.0196 | 0.00% |
| recommended.ndcg@100 | 0.0346 | 0.0346 | 0.00% |
| recommended.recall@100 | 0.0600 | 0.0600 | 0.00% |

## What the index changes

The same frozen lists from the HNSW index at search width 320.

| Metric | Exact search | HNSW index |
| --- | --- | --- |
| ndcg@10 | 0.0333 | 0.0288 |
| recall@10 | 0.0344 | 0.0286 |
| coverage@10 | 0.0122 | 0.0097 |
| ndcg@100 | 0.0512 | 0.0373 |
| recall@100 | 0.0843 | 0.0550 |
| coverage@100 | 0.0702 | 0.0498 |

## What up-to-date history changes

Share of test-day plays found in the list, asked just before each play (fresh)
or taken from the lists made at the start of the day (frozen). HNSW index.

| Metric | Frozen | Fresh |
| --- | --- | --- |
| hit@10 | 0.0110 | 0.0182 |
| hit@100 | 0.0535 | 0.0814 |

## By kind of play

The same lists, scored against the plays listeners chose themselves and against the plays
that came from recommendations. HNSW index.

| Plays scored against | Listeners | Plays | NDCG@10 | Recall@100 | Fresh hit@10 |
| --- | --- | --- | --- | --- | --- |
| All plays | 4,599 | 157,695 | 0.0288 | 0.0550 | 0.0182 |
| Organic (the listener chose the track) | 3,238 | 73,766 | 0.0266 | 0.0580 | 0.0285 |
| Recommended (the service suggested it) | 2,858 | 83,929 | 0.0177 | 0.0466 | 0.0093 |

## Checks

- Parity within 1% of Python: PASS
- Two replays identical (166,903 requests each): PASS
