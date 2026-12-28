package dev.encore.bench;

import dev.encore.event.EventFile;
import dev.encore.features.ArtistMap;
import dev.encore.index.Dot;
import dev.encore.index.TrackVectors;
import dev.encore.model.OnnxTasteEncoder;
import dev.encore.recommend.Retriever;
import dev.encore.recommend.TasteEncoder;
import dev.encore.replay.Replay;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Replays the event file through the engine and checks the result three ways:
 * the frozen-list metrics from exact search must match the Python offline
 * metrics within 1%, two full replays through the index must be identical, and
 * the report shows what the index and up-to-date history each change.
 *
 * <pre>
 *   --events data/events.bin
 *   --artifacts artifacts          track_vectors.bin, user_encoder.onnx, offline_metrics.txt
 *   --artists data/track_artists.bin   optional
 *   --index artifacts/hnsw.bin         optional; built from the track vectors when absent
 *   --ef 320                           search width; lists are 100 long, so it must be well above 100
 *   --out docs/replay-results.md
 * </pre>
 *
 * Exits with status 1 when a check fails, so CI can run it.
 */
public final class ReplayReport {

    private static final double TOLERANCE = 0.01;

    public static void main(String[] args) throws Exception {
        Map<String, String> options = Runs.options(args);
        Path artifacts = Path.of(options.getOrDefault("--artifacts", "artifacts"));
        try (OnnxTasteEncoder encoder = new OnnxTasteEncoder(artifacts.resolve("user_encoder.onnx"))) {
            boolean passed = report(encoder, Path.of(options.getOrDefault("--events", "data/events.bin")), artifacts,
                    options.get("--artists"), options.get("--index"),
                    Integer.parseInt(options.getOrDefault("--ef", "320")), options.get("--out"));
            if (!passed) {
                System.exit(1);
            }
        }
    }

    static boolean report(TasteEncoder encoder, Path eventsPath, Path artifacts, String artistsPath,
                          String indexPath, int ef, String out) throws IOException {
        EventFile events = EventFile.open(eventsPath);
        TrackVectors tracks = TrackVectors.load(artifacts.resolve("track_vectors.bin"));
        ArtistMap artists = artistsPath == null ? ArtistMap.none() : ArtistMap.load(Path.of(artistsPath));
        Dot dot = Runs.dot();

        Replay.Result exact = replay(events, encoder, tracks, artists, Retriever.exact(tracks, dot), false);
        Retriever index = Runs.retriever(tracks, dot, false, indexPath, ef);
        Replay.Result first = replay(events, encoder, tracks, artists, index, true);
        Replay.Result second = replay(events, encoder, tracks, artists, index, true);

        Map<String, Double> python = readMetrics(artifacts.resolve("offline_metrics.txt"));
        boolean parity = true;
        List<String> lines = new ArrayList<>(List.of(
                "# Replay results",
                "",
                String.format(Locale.ROOT, "- Events: %,d (%s)", events.count(), eventsPath),
                String.format(Locale.ROOT, "- Listeners ranked: %,d; tracks in training: %,d; test-day plays scored: %,d",
                        exact.listeners(), exact.trainTracks(), exact.testPlays()),
                "",
                "## Parity with the Python evaluation",
                "",
                "Lists frozen 30 minutes before the test day, exact search on both sides.",
                "",
                "| Metric | Python | Java replay | Difference |",
                "| --- | --- | --- | --- |"));
        for (Map.Entry<String, Double> metric : python.entrySet()) {
            double java = Runs.metric(exact, metric.getKey());
            double difference = Math.abs(java - metric.getValue()) / Math.max(Math.abs(metric.getValue()), 1e-12);
            parity &= difference <= TOLERANCE;
            lines.add(String.format(Locale.ROOT, "| %s | %.4f | %.4f | %.2f%% |", metric.getKey(), metric.getValue(),
                    java, 100 * difference));
        }
        boolean identical = first.equals(second);

        lines.addAll(List.of("", "## What the index changes", "",
                String.format(Locale.ROOT, "The same frozen lists from the HNSW index at search width %d.", ef), "",
                "| Metric | Exact search | HNSW index |", "| --- | --- | --- |"));
        for (Map.Entry<String, Double> metric : exact.benchmark().entrySet()) {
            lines.add(String.format(Locale.ROOT, "| %s | %.4f | %.4f |", metric.getKey(), metric.getValue(),
                    first.benchmark().get(metric.getKey())));
        }
        lines.addAll(List.of("", "## What up-to-date history changes", "",
                "Share of test-day plays found in the list, asked just before each play (fresh)",
                "or taken from the lists made at the start of the day (frozen). HNSW index.", "",
                "| Metric | Frozen | Fresh |", "| --- | --- | --- |"));
        for (Map.Entry<String, Double> metric : first.fresh().entrySet()) {
            lines.add(String.format(Locale.ROOT, "| %s | %.4f | %.4f |", metric.getKey(),
                    first.frozen().get(metric.getKey()), metric.getValue()));
        }
        lines.addAll(List.of("", "## By kind of play", "",
                "The same lists, scored against the plays listeners chose themselves and against the plays",
                "that came from recommendations. HNSW index.", "",
                "| Plays scored against | Listeners | Plays | NDCG@10 | Recall@100 | Fresh hit@10 |",
                "| --- | --- | --- | --- | --- | --- |"));
        for (Map.Entry<String, Replay.Slice> slice : Runs.bySource(first).entrySet()) {
            Replay.Slice scored = slice.getValue();
            lines.add(String.format(Locale.ROOT, "| %s | %,d | %,d | %.4f | %.4f | %.4f |", slice.getKey(),
                    scored.listeners(), scored.plays(), scored.benchmark().get("ndcg@10"),
                    scored.benchmark().get("recall@100"), scored.fresh().get("hit@10")));
        }
        lines.addAll(List.of("", "## Checks", "",
                "- Parity within 1% of Python: " + (parity && !python.isEmpty() ? "PASS" : "FAIL"),
                String.format(Locale.ROOT, "- Two replays identical (%,d requests each): %s", first.requests(),
                        identical ? "PASS" : "FAIL")));

        Runs.publish(lines, out);
        return parity && !python.isEmpty() && identical;
    }

    private static Replay.Result replay(EventFile events, TasteEncoder encoder, TrackVectors tracks,
                                        ArtistMap artists, Retriever retriever, boolean streaming) throws IOException {
        return Runs.withEngine(encoder, tracks, artists, retriever, null, 0,
                (engine, clock) -> new Replay(events, engine, clock, Runs.TEST_START, Runs.GAP).run(streaming));
    }

    /** One "name value" pair per line, as the Python exporter writes them. */
    static Map<String, Double> readMetrics(Path path) throws IOException {
        Map<String, Double> metrics = new LinkedHashMap<>();
        if (Files.exists(path)) {
            for (String line : Files.readAllLines(path)) {
                String[] parts = line.trim().split(" ");
                if (parts.length == 2) {
                    metrics.put(parts[0], Double.parseDouble(parts[1]));
                }
            }
        }
        return metrics;
    }
}
