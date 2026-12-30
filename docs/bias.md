# Bias study

Yambda marks each play as organic (the listener chose it) or as coming from the
service's recommendations. This report scores every model against each kind of play,
and compares fitting on all plays with fitting on organic plays only.

Method: positive listens only; fitted on everything up to 30 minutes before the last
day; scored on the last day. The lists are the same in every column; only the plays
they are scored against change.

## The data

| | All plays | Organic | Recommended |
| --- | --- | --- | --- |
| Training plays | 29,280,230 | 14,047,262 (48.0%) | 15,232,968 (52.0%) |
| Test-day plays | 157,695 | 73,766 (46.8%) | 83,929 (53.2%) |
| Test-day listeners | 4,599 | 3,238 | 2,858 |
| Share of test-day plays on the 6,293 most-played tracks (top 1%) | 35.4% | 35.5% | 35.3% |

## NDCG@10 by kind of play

| Model | Fitted on | All plays | Organic | Recommended |
| --- | --- | --- | --- | --- |
| MostPop | all plays | 0.0172 | 0.0169 | 0.0102 |
| MostPop | organic plays | 0.0172 | 0.0171 | 0.0096 |
| ItemKNN | all plays | 0.0721 | 0.0909 | 0.0190 |
| ItemKNN | organic plays | 0.0880 | 0.1206 | 0.0126 |
| Retrieval model | all plays | 0.0333 | 0.0325 | 0.0186 |
| Retrieval model | organic plays | 0.0806 | 0.1082 | 0.0127 |

## Recall@100 by kind of play

| Model | Fitted on | All plays | Organic | Recommended |
| --- | --- | --- | --- | --- |
| MostPop | all plays | 0.0327 | 0.0377 | 0.0276 |
| MostPop | organic plays | 0.0315 | 0.0413 | 0.0215 |
| ItemKNN | all plays | 0.1104 | 0.1402 | 0.0620 |
| ItemKNN | organic plays | 0.1173 | 0.1813 | 0.0365 |
| Retrieval model | all plays | 0.0843 | 0.0953 | 0.0600 |
| Retrieval model | organic plays | 0.1264 | 0.1879 | 0.0451 |

## How much of each top ten is hit tracks

Share of top-ten places taken by the 6,293 most-played tracks.

| Model | Fitted on | Share |
| --- | --- | --- |
| MostPop | all plays | 100.0% |
| MostPop | organic plays | 100.0% |
| ItemKNN | all plays | 89.4% |
| ItemKNN | organic plays | 79.6% |
| Retrieval model | all plays | 55.5% |
| Retrieval model | organic plays | 55.6% |
