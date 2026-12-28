package dev.encore.bench;

import dev.encore.event.Event;
import dev.encore.event.EventFile;
import dev.encore.features.ArtistMap;
import dev.encore.features.FeatureConfig;
import dev.encore.index.TrackVectors;
import dev.encore.model.OnnxTasteEncoder;
import dev.encore.rank.CandidateFeatures;
import dev.encore.rank.TreeRanker;
import dev.encore.recommend.Retriever;
import dev.encore.recommend.TasteEncoder;
import java.io.IOException;
import java.io.PrintStream;
import java.lang.management.GarbageCollectorMXBean;
import java.lang.management.ManagementFactory;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.BitSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicReferenceArray;
import jdk.jfr.consumer.RecordedEvent;
import jdk.jfr.consumer.RecordingStream;
import org.HdrHistogram.Histogram;
import org.HdrHistogram.Recorder;

/**
 * Measures latency under load, at a series of request rates, and writes the
 * result as a section of a Markdown report. Requests are sent open loop (see
 * {@link OpenLoop}), so a rate the system cannot hold shows up as latency.
 *
 * <p>Two things can be put under load:
 *
 * <pre>
 *   --mode engine   the engine inside this JVM: history, model, index and ranker, without HTTP.
 *                   The feature store is first filled by replaying the event file up to the test
 *                   day. Each request's time is also split by stage, from Flight Recorder events.
 *   --mode http     a running service, over HTTP. Its listeners are first given some history
 *                   by posting plays from the event file.
 * </pre>
 *
 * In both, a share of the requests are events (plays from the test day) and the rest ask for
 * ten recommendations for a listener who has history.
 *
 * <pre>
 *   --events data/events.bin
 *   --rates 100,200,400,800,1600       requests per second, each held for --seconds
 *   --seconds 20                       --warmup-seconds 10 at the first rate comes before, unmeasured
 *   --threads 32                       senders; more than the system can serve at once
 *   --write-percent 10
 *   --title "Engine, G1"               heading of this run's section
 *   --out docs/latency.md              --append true adds the section to an existing report
 *   --json build/demo/latency.json     the same figures for the demo page
 *
 *   engine mode:  --artifacts artifacts  --artists data/track_artists.bin  --index artifacts/hnsw.bin
 *                 --ranker artifacts/holdout/ranker.bin  --candidates 500  --ef 80
 *   http mode:    --url http://localhost:8080  --listeners 2000  --plays 50
 * </pre>
 */
public final class LoadTest {

    private static final int READ = 0;
    private static final int WRITE = 1;
    private static final int K = 10;

    private static final String[] STAGE_FIELDS =
            {"historyNanos", "encodeNanos", "retrieveNanos", "featureNanos", "rankNanos"};
    private static final String[] STAGE_NAMES = {"Copy the listener's history", "Run the model",
        "Search the index", "Read candidate features", "Score candidates and pick"};

    /** What to run and how the report should describe it. */
    private record Plan(double[] rates, double seconds, double warmupSeconds, int threads, int writePercent,
                        String title, String out, boolean append, String json) {
    }

    /** Upper edges, in milliseconds, of the latency ranges counted for the demo page's histogram. */
    private static final double[] BUCKET_MILLIS =
            {0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096};

    public static void main(String[] args) throws Exception {
        Map<String, String> options = Runs.options(args);
        if (options.getOrDefault("--mode", "engine").equals("http")) {
            http(options);
        } else {
            Path artifacts = Path.of(options.getOrDefault("--artifacts", "artifacts"));
            try (OnnxTasteEncoder encoder = new OnnxTasteEncoder(artifacts.resolve("user_encoder.onnx"))) {
                engine(encoder, options);
            }
        }
    }

    private static Plan plan(Map<String, String> options, String defaultTitle) {
        double[] rates = Arrays.stream(options.getOrDefault("--rates", "100,200,400,800,1600").split(","))
                .mapToDouble(Double::parseDouble).toArray();
        return new Plan(rates,
                Double.parseDouble(options.getOrDefault("--seconds", "20")),
                Double.parseDouble(options.getOrDefault("--warmup-seconds", "10")),
                Integer.parseInt(options.getOrDefault("--threads", "32")),
                Integer.parseInt(options.getOrDefault("--write-percent", "10")),
                options.getOrDefault("--title", defaultTitle), options.get("--out"),
                Boolean.parseBoolean(options.getOrDefault("--append", "false")), options.get("--json"));
    }

    static void engine(TasteEncoder encoder, Map<String, String> options) throws IOException {
        Plan plan = plan(options, "Engine in process");
        Path artifacts = Path.of(options.getOrDefault("--artifacts", "artifacts"));
        EventFile events = EventFile.open(Path.of(options.getOrDefault("--events", "data/events.bin")));
        TrackVectors tracks = TrackVectors.load(artifacts.resolve("track_vectors.bin"));
        ArtistMap artists = options.containsKey("--artists")
                ? ArtistMap.load(Path.of(options.get("--artists"))) : ArtistMap.none();
        TreeRanker ranker = options.containsKey("--ranker")
                ? TreeRanker.load(Path.of(options.get("--ranker")),
                        new CandidateFeatures(FeatureConfig.standard()).names())
                : null;
        int candidates = Integer.parseInt(options.getOrDefault("--candidates", "500"));
        int ef = Integer.parseInt(options.getOrDefault("--ef", Integer.toString(ranker == null ? 80 : 2 * candidates)));
        Retriever retriever = Runs.retriever(tracks, Runs.dot(), false, options.get("--index"), ef);

        Runs.withEngine(encoder, tracks, artists, retriever, ranker, candidates, (engine, clock) -> {
            // Fill the feature store with everything before the test day.
            BitSet known = new BitSet();
            int next = 0;
            for (; next < events.count() && events.ts(next) < Runs.TEST_START; next++) {
                Event event = events.get(next);
                clock.advanceTo(event.ts());
                engine.accept(event);
                if (event.isPositiveListen()) {
                    known.set(event.uid());
                }
            }
            clock.advanceTo(Runs.TEST_START);
            int[] listeners = known.stream().toArray();
            if (listeners.length == 0) {
                throw new IOException("no listener has a play before the test day");
            }

            // Events arrive in file order from the test day; one lock keeps the clock and the log in step.
            int[] cursor = {next};
            Object writing = new Object();
            OpenLoop.Task task = index -> {
                long choice = mix(index);
                if (Long.remainderUnsigned(choice, 100) < plan.writePercent()) {
                    synchronized (writing) {
                        if (cursor[0] < events.count()) {
                            Event event = events.get(cursor[0]++);
                            if (event.ts() > clock.now()) {
                                clock.advanceTo(event.ts());
                            }
                            engine.accept(event);
                            return WRITE;
                        }
                    }
                }
                engine.recommend(listeners[(int) Long.remainderUnsigned(mix(choice), listeners.length)], K);
                return READ;
            };

            List<String> setup = List.of(
                    "- Path measured: the engine inside the load generator's JVM (history, model, index"
                            + (ranker == null ? "" : ", ranker") + "); no HTTP",
                    String.format(Locale.ROOT, "- Catalogue: %,d tracks; %,d listeners with history; %,d events "
                            + "applied before the run", tracks.count(), listeners.length, cursor[0]),
                    ranker == null
                            ? String.format(Locale.ROOT, "- Retrieval only, index search width %d", ef)
                            : String.format(Locale.ROOT, "- Ranker: %,d trees over %,d candidates; index search "
                                    + "width %d", ranker.trees(), candidates, ef));
            try {
                publish(plan, sweep(plan, task, setup, true));
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
                throw new IOException("interrupted", interrupted);
            }
            return null;
        });
    }

    private static void http(Map<String, String> options) throws Exception {
        Plan plan = plan(options, "Service over HTTP");
        String url = options.getOrDefault("--url", "http://localhost:8080");
        HttpTarget target = new HttpTarget(url);
        String health;
        try {
            health = target.health();
        } catch (IOException unreachable) {
            throw new IOException("no service answers at " + url + "; start it first (see the README)", unreachable);
        }
        EventFile events = EventFile.open(Path.of(options.getOrDefault("--events", "data/events.bin")));
        int wanted = Integer.parseInt(options.getOrDefault("--listeners", "2000"));
        int plays = Integer.parseInt(options.getOrDefault("--plays", "50"));

        // The last plays before the test day of the first listeners seen in the file.
        Map<Integer, int[]> recent = new LinkedHashMap<>();
        Map<Integer, Integer> played = new LinkedHashMap<>();
        int next = 0;
        for (; next < events.count() && events.ts(next) < Runs.TEST_START; next++) {
            Event event = events.get(next);
            if (!event.isPositiveListen() || (!recent.containsKey(event.uid()) && recent.size() >= wanted)) {
                continue;
            }
            int count = played.merge(event.uid(), 1, Integer::sum);
            recent.computeIfAbsent(event.uid(), uid -> new int[plays])[(count - 1) % plays] = event.item();
        }
        int[] listeners = recent.keySet().stream().mapToInt(Integer::intValue).toArray();
        if (listeners.length == 0) {
            throw new IOException("no listener has a play before the test day");
        }
        long posted = 0;
        ExecutorService pool = Executors.newFixedThreadPool(plan.threads());
        try {
            List<Future<Integer>> sent = new ArrayList<>();
            for (int uid : listeners) {
                int[] ring = recent.get(uid);
                int count = played.get(uid);
                sent.add(pool.submit(() -> {
                    int n = Math.min(count, plays);
                    for (int i = 0; i < n; i++) {
                        target.listen(uid, ring[(count - n + i) % plays]);   // oldest first
                    }
                    return n;
                }));
            }
            for (Future<Integer> future : sent) {
                posted += future.get();
            }
        } finally {
            pool.shutdown();
        }

        int[] cursor = {next};
        OpenLoop.Task task = index -> {
            long choice = mix(index);
            if (Long.remainderUnsigned(choice, 100) < plan.writePercent()) {
                Event event = null;
                synchronized (cursor) {
                    while (cursor[0] < events.count() && event == null) {
                        Event candidate = events.get(cursor[0]++);
                        event = candidate.isPositiveListen() ? candidate : null;
                    }
                }
                if (event != null) {
                    target.listen(event.uid(), event.item());
                    return WRITE;
                }
            }
            target.recommend(listeners[(int) Long.remainderUnsigned(mix(choice), listeners.length)], K);
            return READ;
        };
        List<String> setup = List.of(
                "- Path measured: HTTP round trip to the service at " + url + ", from a generator on the same machine",
                String.format(Locale.ROOT, "- %,d listeners given history first, by posting %,d plays", listeners.length,
                        posted),
                "- Service health before the run: `" + health + "`",
                "- The JVM and collector named above are the load generator's; the service's are in this "
                        + "section's title");
        publish(plan, sweep(plan, task, setup, false));
    }

    /**
     * Runs the warm-up and then each rate, and returns the report section.
     *
     * @param stages true when the engine runs in this JVM, which adds its stage times and this JVM's collections
     */
    private static List<String> sweep(Plan plan, OpenLoop.Task task, List<String> setup, boolean stages)
            throws InterruptedException {
        int rates = plan.rates().length;
        Recorder[][] stageTimes = new Recorder[rates][STAGE_FIELDS.length];
        for (Recorder[] row : stageTimes) {
            for (int s = 0; s < row.length; s++) {
                row[s] = new Recorder(OpenLoop.MAX_NANOS, 3);
            }
        }
        // When each rate's run began. An event belongs to the latest run that began before it did,
        // and events from the warm-up, which precede every run, are dropped.
        AtomicReferenceArray<Instant> began = new AtomicReferenceArray<>(rates);
        RecordingStream stream = null;
        if (stages) {
            stream = new RecordingStream();
            stream.enable("encore.Recommend");
            stream.onEvent("encore.Recommend", event -> record(event, began, stageTimes));
            stream.startAsync();
        }

        OpenLoop.run(task, plan.rates()[0], plan.warmupSeconds(), plan.warmupSeconds(), plan.threads(), 2);
        Map<String, long[]> collectorsBefore = collectors();
        List<String> lines = new ArrayList<>(List.of("## " + plan.title(), ""));
        lines.addAll(environment());
        lines.addAll(setup);
        lines.add(String.format(Locale.ROOT, "- Load: open loop from %d threads; %d%% of requests are events; each rate "
                + "held for %.0f s after a %.0f s warm-up", plan.threads(), plan.writePercent(), plan.seconds(),
                plan.warmupSeconds()));
        lines.addAll(List.of("",
                "| Target req/s | Achieved | p50 ms | p90 ms | p99 ms | p99.9 ms | Max ms | Events p99 ms | Errors |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"));
        List<Map<String, Object>> jsonRates = new ArrayList<>();
        for (int r = 0; r < rates; r++) {
            began.set(r, Instant.now());
            OpenLoop.Result result = OpenLoop.run(task, plan.rates()[r], plan.seconds(), plan.seconds(),
                    plan.threads(), 2);
            Histogram reads = result.latency()[READ];
            Histogram writes = result.latency()[WRITE];
            lines.add(String.format(Locale.ROOT, "| %,.0f | %,.0f | %s | %s | %s | %s | %s | %s | %,d |",
                    result.targetRate(), result.achievedRate(), millis(reads, 50), millis(reads, 90),
                    millis(reads, 99), millis(reads, 99.9), millis(reads, 100),
                    writes.getTotalCount() == 0 ? "" : millis(writes, 99), result.errors() + result.abandoned()));
            jsonRates.add(rateJson(result, reads));
        }
        lines.addAll(List.of("",
                "Latency is for recommendation requests and runs from the moment each request was due, so time",
                "spent queued behind slower requests counts. A row where the achieved rate falls short of the",
                "target is past what the system can hold. Errors include requests abandoned in such a row."));

        List<Map<String, Object>> jsonStages = new ArrayList<>();
        if (stream != null) {
            // Only when the engine runs in this JVM do this JVM's collections say anything about it.
            lines.addAll(List.of("", "| Collector | Collections during the measured runs | Time ms |",
                    "| --- | --- | --- |"));
            for (Map.Entry<String, long[]> collector : collectors().entrySet()) {
                long[] before = collectorsBefore.getOrDefault(collector.getKey(), new long[2]);
                lines.add(String.format(Locale.ROOT, "| %s | %,d | %,d |", collector.getKey(),
                        collector.getValue()[0] - before[0], collector.getValue()[1] - before[1]));
            }

            stream.stop();    // delivers the events still in flight
            stream.close();
            Histogram[] first = new Histogram[STAGE_FIELDS.length];
            double total = 0;
            for (int s = 0; s < first.length; s++) {
                first[s] = stageTimes[0][s].getIntervalHistogram();
                total += first[s].getMean() * first[s].getTotalCount();
            }
            lines.addAll(List.of("", String.format(Locale.ROOT, "### Where a request's time goes, at %,.0f requests a second",
                    plan.rates()[0]), "", String.format(Locale.ROOT, "From %,d Flight Recorder events, one per request.",
                    first[0].getTotalCount()), "",
                    "| Stage | Mean µs | p99 µs | Share of the time |", "| --- | --- | --- | --- |"));
            for (int s = 0; s < first.length; s++) {
                double share = first[s].getMean() * first[s].getTotalCount() / Math.max(total, 1);
                lines.add(String.format(Locale.ROOT, "| %s | %,.0f | %,.0f | %.0f%% |", STAGE_NAMES[s],
                        first[s].getMean() / 1e3, first[s].getValueAtPercentile(99) / 1e3, 100 * share));
                Map<String, Object> stage = new LinkedHashMap<>();
                stage.put("name", STAGE_NAMES[s]);
                stage.put("meanMicros", first[s].getMean() / 1e3);
                stage.put("share", share);
                jsonStages.add(stage);
            }
        }
        if (plan.json() != null) {
            Map<String, Object> json = new LinkedHashMap<>();
            json.put("title", plan.title());
            json.put("environment", environment());
            json.put("setup", setup);
            json.put("bucketMillis", Arrays.stream(BUCKET_MILLIS).boxed().toList());
            json.put("rates", jsonRates);
            json.put("stages", jsonStages);
            try {
                Json.write(Path.of(plan.json()), json);
            } catch (IOException failed) {
                throw new java.io.UncheckedIOException(failed);
            }
        }
        return lines;
    }

    /** One rate's figures for the demo page: the percentiles, and how many requests fell in each latency range. */
    private static Map<String, Object> rateJson(OpenLoop.Result result, Histogram reads) {
        Map<String, Object> rate = new LinkedHashMap<>();
        rate.put("target", result.targetRate());
        rate.put("achieved", result.achievedRate());
        rate.put("p50", reads.getValueAtPercentile(50) / 1e6);
        rate.put("p90", reads.getValueAtPercentile(90) / 1e6);
        rate.put("p99", reads.getValueAtPercentile(99) / 1e6);
        rate.put("p999", reads.getValueAtPercentile(99.9) / 1e6);
        rate.put("max", reads.getMaxValue() / 1e6);
        rate.put("errors", result.errors() + result.abandoned());
        List<Long> counts = new ArrayList<>();
        long below = 0;
        for (double edge : BUCKET_MILLIS) {
            long upTo = reads.getCountBetweenValues(0, (long) (edge * 1e6));
            counts.add(upTo - below);
            below = upTo;
        }
        counts.add(reads.getTotalCount() - below);   // slower than the last edge
        rate.put("counts", counts);
        return rate;
    }

    private static void record(RecordedEvent event, AtomicReferenceArray<Instant> began, Recorder[][] stageTimes) {
        Instant at = event.getStartTime();
        int run = -1;
        for (int r = 0; r < began.length(); r++) {
            Instant start = began.get(r);
            if (start != null && !at.isBefore(start)) {
                run = r;
            }
        }
        if (run < 0 || event.getInt("returned") == 0) {
            return;
        }
        for (int s = 0; s < STAGE_FIELDS.length; s++) {
            stageTimes[run][s].recordValue(Math.min(OpenLoop.MAX_NANOS, Math.max(0, event.getLong(STAGE_FIELDS[s]))));
        }
    }

    private static String millis(Histogram histogram, double percentile) {
        return String.format(Locale.ROOT, "%.2f", histogram.getValueAtPercentile(percentile) / 1e6);
    }

    /** The machine and JVM this process runs on. */
    private static List<String> environment() {
        Runtime runtime = Runtime.getRuntime();
        return List.of(
                String.format(Locale.ROOT, "- Machine: %s %s, %d processors", System.getProperty("os.name"),
                        System.getProperty("os.arch"), runtime.availableProcessors()),
                String.format(Locale.ROOT, "- JVM: %s %s, max heap %,d MB, collector: %s",
                        System.getProperty("java.vm.name"), System.getProperty("java.version"),
                        runtime.maxMemory() >> 20, String.join(", ", collectors().keySet())));
    }

    /** Each collector's collections so far and the milliseconds it reports for them. */
    private static Map<String, long[]> collectors() {
        Map<String, long[]> collectors = new LinkedHashMap<>();
        for (GarbageCollectorMXBean collector : ManagementFactory.getGarbageCollectorMXBeans()) {
            collectors.put(collector.getName(),
                    new long[] {Math.max(collector.getCollectionCount(), 0), Math.max(collector.getCollectionTime(), 0)});
        }
        return collectors;
    }

    /** Prints the section and writes it to the report, after what is already there when appending. */
    private static void publish(Plan plan, List<String> section) throws IOException {
        String text = String.join("\n", section) + "\n";
        new PrintStream(System.out, true, StandardCharsets.UTF_8).print(text);
        if (plan.out() == null) {
            return;
        }
        Path path = Path.of(plan.out());
        if (path.toAbsolutePath().getParent() != null) {
            Files.createDirectories(path.toAbsolutePath().getParent());
        }
        if (plan.append() && Files.exists(path)) {
            Files.writeString(path, "\n" + text, StandardOpenOption.APPEND);
        } else {
            Files.writeString(path, "# Latency\n\n" + text);
        }
    }

    private static long mix(long z) {
        z = (z + 0x9E3779B97F4A7C15L);
        z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
        z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
        return z ^ (z >>> 31);
    }
}
