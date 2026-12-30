# Ranker

- Feature log: 32,217,000 candidates in 64,434 requests over 7 days
- Candidates the listener went on to play: 103,276
- Requests with at least one played candidate: 18,094 for training, 3,262 on the held-out day
- Trees kept: 129

## Held-out day

The last logged day, scored like the benchmark over 4,627 listeners who played something that day.

| Metric | Retrieval order | Ranker order |
| --- | --- | --- |
| ndcg@10 | 0.0298 | 0.1050 |
| recall@10 | 0.0293 | 0.0895 |
| ndcg@100 | 0.0390 | 0.0859 |
| recall@100 | 0.0586 | 0.0900 |

## What the ranker uses

Share of the total gain from splits on each feature.

| Feature | Share |
| --- | --- |
| track_recent_plays | 56.7% |
| artist_share | 24.6% |
| artist_plays | 5.7% |
| track_popularity_24h | 3.7% |
| track_popularity_1h | 1.7% |
| retrieval_score_gap | 1.6% |
| retrieval_rank | 1.5% |
| track_last_played_seconds | 1.4% |
| track_plays | 1.1% |
| retrieval_score | 0.8% |
| listener_plays | 0.7% |
| listener_idle_seconds | 0.3% |
| listener_recent_plays | 0.1% |
