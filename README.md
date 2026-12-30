# Encore

A real-time music recommender whose accuracy numbers are verified by replaying
history through the serving path. Models are trained in Python; the serving
system is written in Java.

A listener's recent plays go through a transformer to become a taste vector, a
hand-written HNSW index finds 500 candidate tracks, and gradient-boosted trees
re-order them. The whole path is then fed a day of real listening, event by event,
on a simulated clock, and must reproduce the offline numbers.

**Live demo:** https://srajald.github.io/Encore/ replays real listeners' test day, play by play.

## Results

Measured on [Yambda-50M](https://huggingface.co/datasets/yandex/yambda): 47.8 million
events, 9,208 listeners, 629,298 tracks, with the benchmark's own split and metrics.

| | NDCG@10 |
| --- | --- |
| Most popular | 0.0172 |
| ItemKNN | 0.0721 |
| Encore, retrieval alone | 0.0291 |
| Encore, retrieval and ranker | **0.1007** |

- The Java replay of all 47.8 million events matches Python on 14 metrics to four decimals, and two replays return identical lists for all 166,903 requests.
- Java's ranker scores equal LightGBM's exactly on 20,000 logged candidates.
- The engine answers in 7.3 ms at the median and 20.6 ms at p99 at 400 requests a second on 4 cores, measured open-loop.
- The system is five times more accurate on plays listeners chose themselves (0.126) than on plays that came from recommendations (0.024).

The retrieval model was trained for 8,000 steps and is weaker than the published
SASRec; the ranker carries the result. [docs/results.md](docs/results.md) has every
number, the weak points included, and
[notebooks/encore-kaggle.ipynb](notebooks/encore-kaggle.ipynb) reproduces them.

## What is checked

Each of these is a test that fails the build, not a claim:

| Check | How |
| --- | --- |
| The service scores what the notebook scores | The Java replay's metrics must match Python's within 1% (on Yambda-50M they match to four decimals; on generated data, to ten) |
| Same input, same output | Two replays must return identical lists; two feature logs must be identical byte for byte |
| No feature sees the future | The feature store refuses any read past the clock; a Python audit recomputes logged features from older events only |
| The ranker in Java is the ranker that was trained | Java's tree scores must equal LightGBM's exactly on 20,000 logged candidates |

[docs/design.md](docs/design.md) explains the design and the choices behind it.
[docs/results.md](docs/results.md) lists every headline number and the command that produces it.

## Try it

With Docker, one command builds everything, runs the checks on generated data and
starts the service:

```bash
docker build -t encore . && docker run --rm -p 8080:8080 encore
curl 'localhost:8080/recommendations?listener=1&k=10'
```

Without Docker (JDK 21, Maven, Python 3.10 or newer):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e "python[dev,train,rank,bench]"     # on macOS, LightGBM also needs: brew install libomp
mvn -f java/pom.xml verify
bash scripts/quickstart.sh                         # trains, checks, then serves on port 8080
```

Neither needs the dataset or a GPU. The replay viewer is a static page: open
`demo/index.html`, or see it [published](https://srajald.github.io/Encore/).

## Layout

```
python/     data pipeline, evaluation, baselines, retrieval model, ranker training, bias report
java/       serving code: index, event log, feature store, engine, ranker, replay, HTTP service, load test
demo/       the replay viewer: a static page and the figures it shows
scripts/    end-to-end runs on generated data
docs/       design notes, results, reports and file formats
notebooks/  the Kaggle notebook that produced the results
data/       dataset and event file (not committed)
artifacts/  trained models, ONNX encoder, track vectors, feature log (not committed)
```

The sections below go through the parts in the order they were built, with the
commands for the real data.

## Phase 1: data and baselines

Requires Python 3.10 or newer.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e "python[dev]"
pytest python

# 1. download the Yambda-50M event files
python -m encore_py.data.download --dest data/yambda

# 2. convert them to one time-sorted binary event file
python -m encore_py.data.convert --src data/yambda/flat/50m --out data/events.bin

# 3. score the baselines and write docs/baselines.md
python -m encore_py.baselines.run --events data/events.bin --out docs/baselines.md
```

The evaluation follows the Yambda benchmark: train on everything up to 30
minutes before the last day, test on the last day, and count a listen as
positive when at least half the track was played.

## Phase 2: retrieval model

A SASRec-style transformer turns a listener's recent plays into a taste vector;
a track's score is the dot product with its vector.

```bash
pip install -e "python[dev,train]"

# choose settings on the validation day
python -m encore_py.retrieval.train --events data/events.bin

# train up to the test gap, score the test day once, save the checkpoint
python -m encore_py.retrieval.train --events data/events.bin --final --out artifacts/retrieval.pt

# write artifacts/user_encoder.onnx and artifacts/track_vectors.bin for the Java service,
# plus artifacts/sample_tastes.bin (taste vectors of 1,000 listeners, used as benchmark queries)
python -m encore_py.retrieval.export --checkpoint artifacts/retrieval.pt --out artifacts --events data/events.bin
```

Training picks a CUDA GPU, then Apple's MPS, then the CPU; override with `--device`.

## Phase 3: vector index

A hand-written HNSW index in Java finds the tracks whose vectors have the highest
dot product with a taste vector. It supports a filter (for tracks just played),
adding vectors after the first build, and saving to disk. The same input always
builds the same graph. Requires JDK 21 or newer and Maven.

```bash
mvn -f java/pom.xml verify     # compile, run the tests, build the benchmark jar

# recall against exact search, and latency, for a range of search widths
java --add-modules jdk.incubator.vector -cp java/encore-bench/target/benchmarks.jar \
    dev.encore.bench.IndexReport --vectors artifacts/track_vectors.bin \
    --queries artifacts/sample_tastes.bin --out docs/index-benchmark.md

# the same table from hnswlib, the reference C++ implementation
pip install -e "python[bench]"
python -m encore_py.index_reference --out docs/index-benchmark-hnswlib.md

# latency percentiles under JMH
java -jar java/encore-bench/target/benchmarks.jar
```

Without model files, `IndexReport --synthetic 200000x64` runs on generated vectors.

## Phase 4: event log and feature store

The Java service keeps its features in memory and can rebuild them after a restart.

- **Event log:** every accepted event is appended to segment files with a checksum per
  record. A half-written final record left by a crash is cut off when the log is opened.
- **Feature store:** each listener's recent plays, time-decayed play counts per track, and
  how often each listener plays each artist. It refuses events from the future and reads
  made behind its newest event, so a feature never includes anything later than the clock.
- **Snapshots:** a checkpoint writes the whole store to disk. A restart loads the newest
  snapshot and replays the log after it, and a state hash confirms the result is identical.

The artist feature needs one more input file:

```bash
python -m encore_py.data.artists --src data/yambda/artist_item_mapping.parquet --out data/track_artists.bin
```

## Phase 5: serving path and replay

The engine joins the parts: it reads a listener's recent plays from the feature store,
encodes them with the exported model through ONNX Runtime, and asks the index for the
best tracks. A Spring Boot module puts it behind three endpoints.

The replay harness feeds the recorded events through that same engine on a simulated
clock and scores what it recommends. It checks two things and fails if either breaks:

- **Parity:** metrics from the Java replay match the Python offline metrics within 1%.
- **Determinism:** two replays return identical lists.

Try the whole pipeline on a small generated dataset, with no download and no GPU:

```bash
mvn -f java/pom.xml verify
bash scripts/replay-synthetic.sh      # writes build/synthetic/replay-results.md
```

On the real data, after phases 1 and 2:

```bash
java --add-modules jdk.incubator.vector -cp java/encore-bench/target/benchmarks.jar \
    dev.encore.bench.ReplayReport --events data/events.bin --artifacts artifacts \
    --artists data/track_artists.bin --out docs/replay-results.md
```

Run the service against a folder of exported model files:

```bash
java --add-modules jdk.incubator.vector -jar java/encore-service/target/encore-service-0.1.0.jar \
    --encore.artifacts=build/synthetic/artifacts --encore.state=build/synthetic/state

curl -X POST localhost:8080/events -H 'Content-Type: application/json' -d '{"listener": 1, "track": 42}'
curl 'localhost:8080/recommendations?listener=1&k=10'
curl localhost:8080/health
```

## Phase 6: ranker on logged features

A second stage re-orders what retrieval finds. Retrieval hands over 500 candidates, the
engine computes 13 features for each (how often the listener plays the artist, how popular
the track is right now, where retrieval placed it, and so on), and gradient-boosted trees
score them.

The ranker is trained only on features the service itself logged:

- **One code path.** `CandidateFeatures.java` computes the features for the training log
  and for live requests, so a feature cannot mean one thing in training and another when serving.
- **No future reads.** The log is written by replaying past days on the simulated clock.
  `ranker.audit` recomputes a sample of logged features in Python from the event file alone,
  using only events older than each request, and fails on any difference.
- **Exact scores.** The trees are scored by a small Java class, not a library.
  `RankerReport` fails unless its scores equal LightGBM's on 20,000 logged candidates.

Try it on a small generated dataset:

```bash
pip install -e "python[dev,train,rank]"     # on macOS, LightGBM also needs: brew install libomp
mvn -f java/pom.xml verify
bash scripts/ranker-synthetic.sh            # writes build/synthetic-ranker/ranker-results.md
```

On the real data it takes four steps. The retrieval model behind the log must not have been
trained on the days being logged, or its scores would look better in the log than they
will later; `--holdout-days` trains one that stops before them.

```bash
# 1. a retrieval model that has not seen the last 7 days before the test gap
python -m encore_py.retrieval.train --events data/events.bin --holdout-days 7 --out artifacts/holdout/retrieval.pt
python -m encore_py.retrieval.export --checkpoint artifacts/holdout/retrieval.pt --out artifacts/holdout \
    --events data/events.bin

# 2. replay those 7 days through the engine and log candidates with their features
java --add-modules jdk.incubator.vector -cp java/encore-bench/target/benchmarks.jar \
    dev.encore.bench.LogFeatures --events data/events.bin --artifacts artifacts/holdout \
    --artists data/track_artists.bin --days 7 --out artifacts/features.bin

# 3. audit the log, then train the ranker; the last logged day is held out
python -m encore_py.ranker.audit --log artifacts/features.bin --events data/events.bin \
    --artists data/track_artists.bin
python -m encore_py.ranker.train --log artifacts/features.bin --events data/events.bin \
    --out artifacts/holdout/ranker.bin --report docs/ranker.md

# 4. replay the test day with and without the ranker
java --add-modules jdk.incubator.vector -cp java/encore-bench/target/benchmarks.jar \
    dev.encore.bench.RankerReport --events data/events.bin --artifacts artifacts/holdout \
    --ranker artifacts/holdout/ranker.bin --log artifacts/features.bin \
    --artists data/track_artists.bin --out docs/ranker-results.md
```

Seven days at 500 candidates is about 35 million rows, or 2.4 GB; `--one-in 4` logs a
quarter of the listeners each day. To serve with the ranker, start the service with
`--encore.artifacts=artifacts/holdout --encore.ranker=artifacts/holdout/ranker.bin`.

File formats: [feature log](docs/feature-log.md), [ranker file](docs/ranker-file.md).

## Phase 7: bias study and performance

### What recommendation-driven plays do to the numbers

Yambda marks each play as organic (the listener chose the track) or as coming from the
service's own recommendations. A model can score well just by predicting what the old
recommender pushed. Two things show how much of a score is that:

- Every report scores the same lists three times: against all test-day plays, against
  organic plays only, and against recommendation-driven plays only. The Java replay does
  this too, and its split figures are checked against Python's like the rest.
- `--organic-only` fits the retrieval model on organic plays alone; the bias report compares
  it, and the baselines fitted the same way, with models fitted on every play.

```bash
bash scripts/bias-synthetic.sh      # generated data with a push towards hit tracks; writes build/synthetic-bias/bias.md

# on the real data: fit once more on organic plays, then write docs/bias.md
python -m encore_py.retrieval.train --events data/events.bin --final --organic-only \
    --out artifacts/retrieval-organic.pt
python -m encore_py.eval.bias --events data/events.bin --out docs/bias.md
```

### Latency under load

`LoadTest` sends requests at a fixed rate and steps the rate up until the system falls
behind. It is open loop: each request has a due time set in advance, and its latency runs
from that due time, so the wait behind a slow request is counted instead of hidden.
It can load the engine inside its own JVM (no HTTP) or the running service over HTTP.

Every request is also a JDK Flight Recorder event (`encore.Recommend`) carrying the time
spent in each stage: history, model, index, features, ranker. The engine run prints that
breakdown; with nothing recording, the event costs next to nothing.

```bash
bash scripts/latency-synthetic.sh   # after ranker-synthetic.sh; G1 and ZGC, engine and service;
                                    # writes build/synthetic-ranker/latency.md
```

On the real data, one run per collector. `--index` saves the index on the first run and
loads it afterwards; building it takes minutes.

```bash
java -XX:+UseG1GC -Xmx6g --add-modules jdk.incubator.vector -cp java/encore-bench/target/benchmarks.jar \
    dev.encore.bench.LoadTest --mode engine --events data/events.bin --artifacts artifacts/holdout \
    --artists data/track_artists.bin --ranker artifacts/holdout/ranker.bin \
    --index artifacts/holdout/hnsw.bin --title "Engine in process, G1" --out docs/latency.md

# the service over HTTP: start it, then point the load test at it
java -XX:+UseZGC -Xmx6g --add-modules jdk.incubator.vector -jar java/encore-service/target/encore-service-0.1.0.jar \
    --encore.artifacts=artifacts/holdout --encore.ranker=artifacts/holdout/ranker.bin \
    --encore.artists=data/track_artists.bin --encore.state=state &
java -cp java/encore-bench/target/benchmarks.jar dev.encore.bench.LoadTest --mode http \
    --url http://localhost:8080 --events data/events.bin --title "Service over HTTP, ZGC" \
    --out docs/latency.md --append true
```

To see where the time goes inside the JVM, add a recording to any of those `java` commands:

```bash
-XX:StartFlightRecording=filename=build/load.jfr,settings=profile    # add after "java"

jfr view hot-methods build/load.jfr                                   # the methods using the most CPU
jfr print --events encore.Recommend build/load.jfr | head -40         # stage times, request by request
```

## Phase 8: replay viewer and release

`demo/` is a static page with no build step and no dependencies. It replays a few
listeners' test day play by play, showing the ten tracks recommended before each play
and whether the next play was among them, with retrieval alone or with the ranker. Below
that it shows the full-day results, latency under load, the index against hnswlib, and
the organic-against-recommended comparison.

The page reads one file, `demo/data.js`. The copy in the repository was made from
Yambda-50M by the notebook, and the page names its dataset at the top. To rebuild it
from generated data instead:

```bash
bash scripts/demo-synthetic.sh      # generated data again; about ten minutes on a laptop
node demo/test.js                   # checks the arithmetic the page does
```

For the real data, run the reports you already have with `--json` and gather them.
Each one adds a file to `build/demo`; a panel whose file is missing says what to run.

```bash
J="java --add-modules jdk.incubator.vector -cp java/encore-bench/target/benchmarks.jar"
A="--events data/events.bin --artifacts artifacts/holdout --artists data/track_artists.bin"
R="--ranker artifacts/holdout/ranker.bin --index artifacts/holdout/hnsw.bin"

$J dev.encore.bench.DemoTrace $A $R --json build/demo/trace.json
$J dev.encore.bench.RankerReport $A $R --log artifacts/features.bin --out docs/ranker-results.md \
    --json build/demo/ranker.json
$J dev.encore.bench.LoadTest --mode engine $A $R --out docs/latency.md --json build/demo/latency.json
$J dev.encore.bench.IndexReport --vectors artifacts/holdout/track_vectors.bin \
    --queries artifacts/holdout/sample_tastes.bin --out docs/index-benchmark.md --json build/demo/index.json
python -m encore_py.index_reference --vectors artifacts/holdout/track_vectors.bin \
    --queries artifacts/holdout/sample_tastes.bin --json build/demo/hnswlib.json
python -m encore_py.eval.bias --events data/events.bin --out docs/bias.md --json build/demo/bias.json

python -m encore_py.demo --dir build/demo --out demo/data.js --dataset "Yambda-50M"
```

The replay holds a dozen listeners' plays for one day, as anonymous track numbers; no
other part of the dataset goes into the page.

To publish it, push to GitHub and set Pages to deploy from GitHub Actions (Settings,
Pages, Source). `.github/workflows/pages.yml` then builds and tests the project, proves
the page's data can be rebuilt from scratch, and publishes the `demo` folder as it is
in the repository.

## Data

[Yambda](https://huggingface.co/datasets/yandex/yambda) by Yandex, published for
scientific and research purposes under Apache 2.0.

## Licence

The code is under the [MIT licence](LICENSE). The Yambda dataset is Yandex's, under
Apache 2.0; none of it is in this repository except the aggregate figures in `docs/`
and the anonymous ids of twelve listeners' test-day plays in `demo/data.js`.
