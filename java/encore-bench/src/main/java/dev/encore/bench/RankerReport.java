package dev.encore.bench;

import dev.encore.event.EventFile;
import dev.encore.features.ArtistMap;
import dev.encore.features.FeatureConfig;
import dev.encore.index.TrackVectors;
import dev.encore.model.OnnxTasteEncoder;
import dev.encore.rank.CandidateFeatures;
import dev.encore.rank.FeatureLog;
import dev.encore.rank.Ranker;
import dev.encore.rank.TreeRanker;
import dev.encore.recommend.Retriever;
import dev.encore.recommend.TasteEncoder;
import dev.encore.replay.Replay;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.DoubleBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Replays the test day twice through the same engine, once with retrieval
 * alone and once with the ranker on top, and reports both. Two things are
 * checked: the Java scorer must reproduce LightGBM's own scores on logged
 * rows, and two replays with the ranker must be identical.
 *
 * <pre>
 *   --events data/events.bin
 *   --artifacts artifacts/holdout      the model whose candidates the ranker was trained on
 *   --ranker artifacts/ranker.bin      ranker_scores.bin is expected beside it
 *   --log artifacts/features.bin       the feature log the ranker was trained on
 *   --artists data/track_artists.bin   optional
 *   --candidates 500                   tracks retrieval hands to the ranker
 *   --exact false                      true scores every track instead of using the index
 *   --index artifacts/holdout/hnsw.bin optional; built from the track vectors when absent
 *   --ef 1000                          search width of the index; keep it well above --candidates
 *   --out docs/ranker-results.md
 *   --json build/demo/ranker.json      the same figures for the demo page
 * </pre>
 *
 * Exits with status 1 when a check fails, so CI can run it.
 */
public final class RankerReport {

    private static final int PARITY_ROWS = 20_000;
    private static final double PARITY_TOLERANCE = 1e-9;

    public static void main(String[] args) throws Exception {
        Map<String, String> options = Runs.options(args);
        Path artifacts = Path.of(options.getOrDefault("--artifacts", "artifacts/holdout"));
        try (OnnxTasteEncoder encoder = new OnnxTasteEncoder(artifacts.resolve("user_encoder.onnx"))) {
            if (!report(encoder, options)) {
                System.exit(1);
            }
        }
    }

    static boolean report(TasteEncoder encoder, Map<String, String> options) throws IOException {
        Path artifacts = Path.of(options.getOrDefault("--artifacts", "artifacts/holdout"));
        Path rankerPath = Path.of(options.getOrDefault("--ranker", "artifacts/ranker.bin"));
        Path logPath = Path.of(options.getOrDefault("--log", "artifacts/features.bin"));
        Path eventsPath = Path.of(options.getOrDefault("--events", "data/events.bin"));
        int candidates = Integer.parseInt(options.getOrDefault("--candidates", "500"));
        boolean exact = Boolean.parseBoolean(options.getOrDefault("--exact", "false"));
        int ef = Integer.parseInt(options.getOrDefault("--ef", Integer.toString(2 * candidates)));

        EventFile events = EventFile.open(eventsPath);
        TrackVectors tracks = TrackVectors.load(artifacts.resolve("track_vectors.bin"));
        ArtistMap artists = options.containsKey("--artists")
                ? ArtistMap.load(Path.of(options.get("--artists"))) : ArtistMap.none();
        Retriever retriever = Runs.retriever(tracks, Runs.dot(), exact, options.get("--index"), ef);
        TreeRanker ranker = TreeRanker.load(rankerPath, new CandidateFeatures(FeatureConfig.standard()).names());

        double[] parity = scoreParity(ranker, logPath,
                rankerPath.resolveSibling(rankerPath.getFileName().toString().replace(".bin", "_scores.bin")));
        Replay.Result alone = replay(events, encoder, tracks, artists, retriever, null, 0);
        Replay.Result ranked = replay(events, encoder, tracks, artists, retriever, ranker, candidates);
        Replay.Result again = replay(events, encoder, tracks, artists, retriever, ranker, candidates);
        boolean identical = ranked.equals(again);
        boolean scoresMatch = parity[0] > 0 && parity[1] <= PARITY_TOLERANCE;

        List<String> lines = new ArrayList<>(List.of(
                "# Ranker results",
                "",
                String.format(Locale.ROOT, "- Events: %,d (%s)", events.count(), eventsPath),
                String.format(Locale.ROOT, "- Listeners ranked: %,d; test-day plays scored: %,d", alone.listeners(),
                        alone.testPlays()),
                String.format(Locale.ROOT, "- Ranker: %,d trees over %d features, re-ordering %,d candidates from %s",
                        ranker.trees(), ranker.features(), candidates,
                        exact ? "exact search" : "the HNSW index at search width " + ef),
                "",
                "## Lists frozen before the test day",
                "",
                "The benchmark protocol: one list per listener, made 30 minutes before the test day.",
                "",
                "| Metric | Retrieval alone | Retrieval + ranker | Change |",
                "| --- | --- | --- | --- |"));
        for (Map.Entry<String, Double> metric : alone.benchmark().entrySet()) {
            lines.add(row(metric.getKey(), metric.getValue(), ranked.benchmark().get(metric.getKey())));
        }
        lines.addAll(List.of("", "## Asked just before each play", "",
                "Share of test-day plays found in the list. Frozen lists are the ones above; fresh lists",
                "are made just before the play, from history and features current at that moment.", "",
                "| Metric | Retrieval alone | Retrieval + ranker | Change |",
                "| --- | --- | --- | --- |"));
        for (String metric : alone.fresh().keySet()) {
            lines.add(row(metric + ", frozen", alone.frozen().get(metric), ranked.frozen().get(metric)));
            lines.add(row(metric + ", fresh", alone.fresh().get(metric), ranked.fresh().get(metric)));
        }
        lines.addAll(List.of("", "## By kind of play", "",
                "NDCG@10 of the frozen lists against the plays listeners chose themselves and against the",
                "plays that came from recommendations.", "",
                "| Plays scored against | Plays | Retrieval alone | Retrieval + ranker | Change |",
                "| --- | --- | --- | --- | --- |"));
        Map<String, Replay.Slice> rankedSlices = Runs.bySource(ranked);
        for (Map.Entry<String, Replay.Slice> slice : Runs.bySource(alone).entrySet()) {
            double before = slice.getValue().benchmark().get("ndcg@10");
            double after = rankedSlices.get(slice.getKey()).benchmark().get("ndcg@10");
            lines.add(String.format(Locale.ROOT, "| %s | %,d | %.4f | %.4f | %+.1f%% |", slice.getKey(),
                    slice.getValue().plays(), before, after, 100 * (after - before) / Math.max(Math.abs(before), 1e-12)));
        }
        lines.addAll(List.of("", "## Checks", "",
                String.format(Locale.ROOT, "- Java scores equal LightGBM's on %,d logged candidates "
                        + "(largest difference %.1e): %s", (long) parity[0], parity[1], scoresMatch ? "PASS" : "FAIL"),
                String.format(Locale.ROOT, "- Two replays with the ranker identical (%,d requests each): %s",
                        ranked.requests(), identical ? "PASS" : "FAIL")));
        Runs.publish(lines, options.get("--out"));
        if (options.containsKey("--json")) {
            Map<String, Object> json = new LinkedHashMap<>();
            json.put("listeners", alone.listeners());
            json.put("candidates", candidates);
            json.put("trees", ranker.trees());
            json.put("alone", sources(alone));
            json.put("ranked", sources(ranked));
            json.put("scoresMatch", scoresMatch);
            json.put("identical", identical);
            Json.write(Path.of(options.get("--json")), json);
        }
        return scoresMatch && identical;
    }

    /** One replay's figures for each kind of play, for the demo page. */
    private static Map<String, Object> sources(Replay.Result result) {
        Map<String, Object> sources = new LinkedHashMap<>();
        String[] names = {"all", "organic", "recommended"};
        Replay.Slice[] slices = {result.all(), result.organic(), result.recommended()};
        for (int s = 0; s < names.length; s++) {
            Map<String, Object> slice = new LinkedHashMap<>();
            slice.put("plays", slices[s].plays());
            slice.put("listeners", slices[s].listeners());
            slice.put("benchmark", slices[s].benchmark());
            slice.put("fresh", slices[s].fresh());
            slice.put("frozen", slices[s].frozen());
            sources.put(names[s], slice);
        }
        return sources;
    }

    private static String row(String name, double before, double after) {
        return String.format(Locale.ROOT, "| %s | %.4f | %.4f | %+.1f%% |", name, before, after,
                100 * (after - before) / Math.max(Math.abs(before), 1e-12));
    }

    private static Replay.Result replay(EventFile events, TasteEncoder encoder, TrackVectors tracks,
                                        ArtistMap artists, Retriever retriever, Ranker ranker, int candidates)
            throws IOException {
        return Runs.withEngine(encoder, tracks, artists, retriever, ranker, candidates,
                (engine, clock) -> new Replay(events, engine, clock, Runs.TEST_START, Runs.GAP).run(true));
    }

    /**
     * Scores the first rows of the feature log and compares them with the
     * scores LightGBM gave the same rows when the ranker was trained.
     *
     * @return how many rows were compared, and the largest difference
     */
    private static double[] scoreParity(TreeRanker ranker, Path logPath, Path scoresPath) throws IOException {
        if (!Files.exists(logPath) || !Files.exists(scoresPath)) {
            return new double[] {0, Double.NaN};
        }
        DoubleBuffer expected = ByteBuffer.wrap(Files.readAllBytes(scoresPath)).order(ByteOrder.LITTLE_ENDIAN)
                .asDoubleBuffer();
        FeatureLog.Rows rows = FeatureLog.read(logPath, Math.min(PARITY_ROWS, expected.remaining()));
        if (!Arrays.equals(rows.names(), ranker.names())) {
            throw new IOException(logPath + " holds different features from the ones the ranker reads");
        }
        double[] scores = new double[rows.count()];
        ranker.score(rows.features(), rows.count(), scores);
        double worst = 0;
        for (int i = 0; i < scores.length; i++) {
            worst = Math.max(worst, Math.abs(scores[i] - expected.get(i)));
        }
        return new double[] {scores.length, worst};
    }
}
