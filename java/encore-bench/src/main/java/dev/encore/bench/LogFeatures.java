package dev.encore.bench;

import dev.encore.event.EventFile;
import dev.encore.features.ArtistMap;
import dev.encore.index.TrackVectors;
import dev.encore.model.OnnxTasteEncoder;
import dev.encore.rank.FeatureLog;
import dev.encore.recommend.Retriever;
import dev.encore.recommend.TasteEncoder;
import dev.encore.replay.TrainingLog;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;
import java.util.Map;

/**
 * Writes the ranker's training data: replays the days before the test gap
 * through the engine and logs every listener's candidates with their features.
 *
 * <pre>
 *   --events data/events.bin
 *   --artifacts artifacts/holdout      track_vectors.bin and user_encoder.onnx of a model trained
 *                                      with the same number of days held out as --days
 *   --artists data/track_artists.bin   optional
 *   --days 7                           how many days to log, ending at the test gap
 *   --candidates 500                   tracks retrieved per request
 *   --exact false                      true scores every track instead of using the index
 *   --index artifacts/holdout/hnsw.bin optional; built from the track vectors when absent
 *   --ef 1000                          search width of the index; keep it well above --candidates
 *   --one-in 1                         ask one listener in this many each day, to keep the log small
 *   --check false                      true writes the log twice and fails unless both are identical
 *   --out artifacts/features.bin
 * </pre>
 */
public final class LogFeatures {

    public static void main(String[] args) throws Exception {
        Map<String, String> options = Runs.options(args);
        Path artifacts = Path.of(options.getOrDefault("--artifacts", "artifacts/holdout"));
        try (OnnxTasteEncoder encoder = new OnnxTasteEncoder(artifacts.resolve("user_encoder.onnx"))) {
            if (!run(encoder, options)) {
                System.exit(1);
            }
        }
    }

    static boolean run(TasteEncoder encoder, Map<String, String> options) throws IOException {
        Path artifacts = Path.of(options.getOrDefault("--artifacts", "artifacts/holdout"));
        Path out = Path.of(options.getOrDefault("--out", "artifacts/features.bin"));
        int days = Integer.parseInt(options.getOrDefault("--days", "7"));
        int candidates = Integer.parseInt(options.getOrDefault("--candidates", "500"));
        int oneIn = Integer.parseInt(options.getOrDefault("--one-in", "1"));
        boolean check = Boolean.parseBoolean(options.getOrDefault("--check", "false"));

        EventFile events = EventFile.open(Path.of(options.getOrDefault("--events", "data/events.bin")));
        TrackVectors tracks = TrackVectors.load(artifacts.resolve("track_vectors.bin"));
        ArtistMap artists = options.containsKey("--artists")
                ? ArtistMap.load(Path.of(options.get("--artists"))) : ArtistMap.none();
        Retriever retriever = Runs.retriever(tracks, Runs.dot(),
                Boolean.parseBoolean(options.getOrDefault("--exact", "false")), options.get("--index"),
                Integer.parseInt(options.getOrDefault("--ef", Integer.toString(2 * candidates))));
        if (out.toAbsolutePath().getParent() != null) {
            Files.createDirectories(out.toAbsolutePath().getParent());
        }

        // The last logged day ends where the test gap begins.
        int firstDay = Runs.TEST_START - Runs.GAP - days * Runs.DAY;
        long started = System.nanoTime();
        TrainingLog.Result first = write(events, encoder, tracks, artists, retriever, firstDay, days, candidates,
                oneIn, out);
        System.out.printf(Locale.ROOT, "%s: %,d candidates in %,d requests over %d days, %,d bytes, %.1f s%n", out,
                first.rows(), first.requests(), first.days(), Files.size(out), (System.nanoTime() - started) / 1e9);
        if (!check) {
            return true;
        }
        Path again = out.resolveSibling(out.getFileName() + ".check");
        try {
            TrainingLog.Result second = write(events, encoder, tracks, artists, retriever, firstDay, days,
                    candidates, oneIn, again);
            boolean identical = first.equals(second) && Files.mismatch(out, again) == -1;
            System.out.println("Two runs wrote identical logs: " + (identical ? "PASS" : "FAIL"));
            return identical;
        } finally {
            Files.deleteIfExists(again);
        }
    }

    private static TrainingLog.Result write(EventFile events, TasteEncoder encoder, TrackVectors tracks,
                                            ArtistMap artists, Retriever retriever, int firstDay, int days,
                                            int candidates, int oneIn, Path out) throws IOException {
        return Runs.withEngine(encoder, tracks, artists, retriever, null, 0, (engine, clock) -> {
            try (FeatureLog log = FeatureLog.create(out, engine.featureNames(), Runs.GAP, Runs.DAY, candidates)) {
                return new TrainingLog(events, engine, clock, firstDay, days, Runs.DAY, Runs.GAP, candidates,
                        oneIn).run(log);
            }
        });
    }
}
