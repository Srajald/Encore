# Baselines on Yambda-50M

Positive listens only (at least half the track played). Train is everything up to
30 minutes before the last day; test is the last day. Published figures are from the
Yambda paper (arXiv 2505.22238).

| Model | Decay hours | NDCG@10 | Recall@10 | Recall@100 | Coverage@100 | Published NDCG@10 | Published Recall@10 | Published Recall@100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MostPop | 0 | 0.0172 | 0.0159 | 0.0327 | 0.0002 | 0.0186 | 0.0064 | 0.0321 |
| DecayPop | 2 | 0.0250 | 0.0250 | 0.0486 | 0.0002 |  |  |  |
| ItemKNN | 0.064 | 0.0721 | 0.0658 | 0.1104 | 0.0753 | 0.0781 | 0.0373 | 0.1297 |

## Data

- events: 47,790,449
- positive listens: 29,439,278
- train listens: 29,280,230
- test listens: 157,695
- train listeners: 9,208
- test listeners: 4,599
- train tracks: 629,298
