package dev.encore.bench;

import dev.encore.features.ArtistMap;
import dev.encore.features.DurableStore;
import dev.encore.features.FeatureConfig;
import dev.encore.index.Dot;
import dev.encore.index.HnswIndex;
import dev.encore.index.TrackVectors;
import dev.encore.log.EventLog;
import dev.encore.rank.Ranker;
import dev.encore.recommend.Catalogue;
import dev.encore.recommend.Engine;
import dev.encore.recommend.Retriever;
import dev.encore.recommend.TasteEncoder;
import dev.encore.replay.Replay;
import dev.encore.time.SimulatedClock;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

/** Shared by the replay reports: the evaluation boundaries, and an engine on a simulated clock to run against. */
final class Runs {

    /** The Yambda benchmark's boundaries, in seconds: the last day is the test day, after a 30-minute gap. */
    static final int DAY = 86_400;
    static final int TEST_START = 26_000_000 - DAY;
    static final int GAP = 1800;

    private Runs() {
    }

    interface Body<T> {
        T run(Engine engine, SimulatedClock clock) throws IOException;
    }

    /** Reads "--name value" pairs. */
    static Map<String, String> options(String[] args) {
        Map<String, String> options = new HashMap<>();
        for (int i = 0; i + 1 < args.length; i += 2) {
            options.put(args[i], args[i + 1]);
        }
        return options;
    }

    /** The Vector API dot product when the JVM has it, else the plain loop. */
    static Dot dot() {
        List<Dot> dots = new ArrayList<>(Inputs.dots().values());
        return dots.get(dots.size() - 1);
    }

    /**
     * Exact search when asked for; otherwise the index. With a path, the index
     * is loaded from it, or built and saved there for the next run when the
     * file does not exist yet. Building takes minutes at full catalogue size.
     */
    static Retriever retriever(TrackVectors tracks, Dot dot, boolean exact, String indexPath, int ef)
            throws IOException {
        if (exact) {
            return Retriever.exact(tracks, dot);
        }
        if (indexPath != null && Files.exists(Path.of(indexPath))) {
            return Retriever.hnsw(HnswIndex.load(Path.of(indexPath), dot), ef);
        }
        HnswIndex index = HnswIndex.build(tracks, 16, 200, 42, dot);
        if (indexPath != null) {
            index.save(Path.of(indexPath));
        }
        return Retriever.hnsw(index, ef);
    }

    /**
     * Runs the body against a new engine with an empty store, a clock at zero
     * and a temporary folder for its log, which is removed afterwards.
     *
     * @param ranker null for retrieval alone
     */
    static <T> T withEngine(TasteEncoder encoder, TrackVectors tracks, ArtistMap artists, Retriever retriever,
                            Ranker ranker, int candidates, Body<T> body) throws IOException {
        Path state = Files.createTempDirectory("encore-replay");
        try {
            SimulatedClock clock = new SimulatedClock(0);
            DurableStore store = DurableStore.open(state, clock, FeatureConfig.standard(), artists,
                    EventLog.DEFAULT_SEGMENT_BYTES);
            try (Engine engine = new Engine(store, Catalogue.of(tracks), encoder, retriever, 0, ranker,
                    candidates)) {
                return body.run(engine, clock);
            }
        } finally {
            try (Stream<Path> files = Files.walk(state)) {
                for (Path path : files.sorted(Comparator.reverseOrder()).toList()) {
                    Files.delete(path);
                }
            }
        }
    }

    /** The three sets of test-day plays a replay is scored against, with the names the reports use. */
    static Map<String, Replay.Slice> bySource(Replay.Result result) {
        Map<String, Replay.Slice> slices = new LinkedHashMap<>();
        slices.put("All plays", result.all());
        slices.put("Organic (the listener chose the track)", result.organic());
        slices.put("Recommended (the service suggested it)", result.recommended());
        return slices;
    }

    /**
     * A metric from the Python side by its name there: plain for all plays, or
     * prefixed with "organic." or "recommended." for those plays only.
     */
    static double metric(Replay.Result result, String name) {
        Replay.Slice slice = result.all();
        if (name.startsWith("organic.")) {
            slice = result.organic();
        } else if (name.startsWith("recommended.")) {
            slice = result.recommended();
        }
        return slice.benchmark().getOrDefault(name.substring(name.indexOf('.') + 1), Double.NaN);
    }

    /** Prints the report and, when a path is given, writes it there too. */
    static void publish(List<String> lines, String out) throws IOException {
        String text = String.join("\n", lines) + "\n";
        new PrintStream(System.out, true, StandardCharsets.UTF_8).print(text);
        if (out != null) {
            Path path = Path.of(out);
            if (path.getParent() != null) {
                Files.createDirectories(path.getParent());
            }
            Files.writeString(path, text);
        }
    }
}
