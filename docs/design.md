# Design notes

## The problem

Recommender projects usually report accuracy from a notebook: a model scores a test
set that was prepared offline. A service computes the same things differently. Its
features arrive event by event, its index is approximate, its model runs in another
runtime. So the service's real accuracy can differ from the notebook's, and nobody
notices. Encore is built so that the two cannot drift apart silently.

## How a recommendation is made

```
plays ──> event log ──> feature store ─┐
                                       ├─> history ─> transformer ─> taste vector
request for a listener ────────────────┘                                  │
                                                                          v
              ten tracks <── tree ranker <── features <── 500 candidates from the HNSW index
```

1. **Event log.** Every play is appended to a checksummed log before it is applied, so
   the feature store can be rebuilt after a crash to the same state, verified by a hash.
2. **Feature store.** In memory, on primitive arrays: each listener's recent plays,
   time-decayed track popularity, plays per listener and artist. Every read checks the
   clock and refuses to return anything newer.
3. **Retrieval.** A SASRec-style transformer, trained in PyTorch and run through ONNX
   Runtime, turns the last 200 plays into a taste vector. A hand-written HNSW index
   returns the tracks with the highest dot product.
4. **Ranking.** Thirteen features are computed for each candidate, and LightGBM trees,
   scored by a small Java class, pick the final ten.

## How it is verified

The replay harness feeds the event file through the engine in time order on a
simulated clock. It asks for recommendations the way the benchmark does (one list per
listener, 30 minutes before the test day) and the way a product would (just before
each play). Four checks follow from it:

- **Parity.** With exact search, the replay's metrics must equal the Python evaluation
  of the same model. A difference means the serving path computes something else.
- **Determinism.** Two replays must return identical lists. The index breaks ties by
  row number and draws its levels from a hash, the feature store uses `StrictMath`,
  and events with equal timestamps have a fixed order.
- **No future reads.** The ranker's training features are logged by the serving code
  during a replay of past days. A Python audit recomputes a sample from the event file
  using only events older than each request.
- **Exact ranker scores.** The exported trees must give LightGBM's own scores, to the
  last bit, on rows from the feature log.

## Choices and what they cost

| Choice | Why | Cost |
| --- | --- | --- |
| HNSW written by hand, not a library | The index is the core data structure; writing it shows how it works and makes it deterministic | Slower than hnswlib (measured in `docs/index-benchmark.md`) |
| Python and Java meet only through files | Each side can be tested alone; every file format is documented and has a cross-language test | Formats to maintain |
| Ranker trained only on logged features | One code path computes features for training and serving, so they cannot disagree | Training data must be produced by a replay first |
| Retrieval model for the log is trained without the logged days | Otherwise its scores look better in the log than they will later | A second training run, and the served model is a few days older |
| Trees in a flat file scored in Java, not ONNX | Scores are identical to LightGBM's and need no extra library | A file format of our own |
| Open-loop load generator | Timing from when a request was due counts queueing; closed-loop tools hide it | Needs more sender threads than the system can serve |
| A Flight Recorder event per request | Stage times with almost no cost when nothing records | JDK-specific |

## What the organic flag is for

The dataset marks each play as organic or as coming from the service's own
recommendations. A model can score well by predicting what the old recommender pushed.
Every report therefore scores against all plays, organic plays and recommended plays,
and the bias report compares models fitted on all plays with models fitted on organic
plays only.

## Limits

- One process, one machine. The log and store are not replicated.
- Tracks are anonymous ids with no audio or text, so a new track cannot be
  recommended until someone plays it.
- A listener with no plays gets an empty list; there is no popularity fallback yet.
- The model is retrained offline; the service loads a fixed model and index at start.
