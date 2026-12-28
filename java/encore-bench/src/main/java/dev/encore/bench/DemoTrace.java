package dev.encore.bench;

import dev.encore.event.Event;
import dev.encore.event.EventFile;
import dev.encore.features.ArtistMap;
import dev.encore.features.FeatureConfig;
import dev.encore.index.TrackVectors;
import dev.encore.model.OnnxTasteEncoder;
import dev.encore.rank.CandidateFeatures;
import dev.encore.rank.TreeRanker;
import dev.encore.recommend.Candidates;
import dev.encore.recommend.Retriever;
import dev.encore.recommend.TasteEncoder;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.BitSet;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Records a short replay for the demo page: for a handful of listeners, every
 * play on the test day with the ten tracks the engine recommended just before
 * it, once in retrieval order and once after the ranker.
 *
 * <p>The whole event file is replayed in time order, so each list is made
 * from exactly what the service would have known at that moment. Only the
 * sampled listeners are asked for recommendations.
 *
 * <pre>
 *   --events data/events.bin
 *   --artifacts artifacts/holdout  --ranker artifacts/holdout/ranker.bin  --artists data/track_artists.bin
 *   --candidates 500  --exact false  --index artifacts/holdout/hnsw.bin  --ef 1000
 *   --listeners 12                 how many listeners to record
 *   --min-plays 8  --max-plays 60  only listeners with at least this many test-day plays; at most this many kept each
 *   --json build/demo/trace.json
 * </pre>
 */
public final class DemoTrace {

    private static final int LIST = 10;

    public static void main(String[] args) throws Exception {
        Map<String, String> options = Runs.options(args);
        Path artifacts = Path.of(options.getOrDefault("--artifacts", "artifacts/holdout"));
        try (OnnxTasteEncoder encoder = new OnnxTasteEncoder(artifacts.resolve("user_encoder.onnx"))) {
            run(encoder, options);
        }
    }

    static void run(TasteEncoder encoder, Map<String, String> options) throws IOException {
        Path artifacts = Path.of(options.getOrDefault("--artifacts", "artifacts/holdout"));
        EventFile events = EventFile.open(Path.of(options.getOrDefault("--events", "data/events.bin")));
        TrackVectors tracks = TrackVectors.load(artifacts.resolve("track_vectors.bin"));
        ArtistMap artists = options.containsKey("--artists")
                ? ArtistMap.load(Path.of(options.get("--artists"))) : ArtistMap.none();
        TreeRanker ranker = TreeRanker.load(Path.of(options.getOrDefault("--ranker", "artifacts/holdout/ranker.bin")),
                new CandidateFeatures(FeatureConfig.standard()).names());
        int candidates = Integer.parseInt(options.getOrDefault("--candidates", "500"));
        int wanted = Integer.parseInt(options.getOrDefault("--listeners", "12"));
        int minPlays = Integer.parseInt(options.getOrDefault("--min-plays", "8"));
        int maxPlays = Integer.parseInt(options.getOrDefault("--max-plays", "60"));
        Retriever retriever = Runs.retriever(tracks, Runs.dot(),
                Boolean.parseBoolean(options.getOrDefault("--exact", "false")), options.get("--index"),
                Integer.parseInt(options.getOrDefault("--ef", Integer.toString(2 * candidates))));

        // Listeners with history before the test day, and how often each plays during it.
        BitSet known = new BitSet();
        Map<Integer, Integer> testPlays = new HashMap<>();
        for (int i = 0; i < events.count(); i++) {
            Event event = events.get(i);
            if (!event.isPositiveListen()) {
                continue;
            }
            if (event.ts() < Runs.TEST_START - Runs.GAP) {
                known.set(event.uid());
            } else if (event.ts() >= Runs.TEST_START && known.get(event.uid())) {
                testPlays.merge(event.uid(), 1, Integer::sum);
            }
        }
        // The choice is by a hash of the listener id, so it is the same on every run and favours no one.
        int[] chosen = testPlays.entrySet().stream().filter(entry -> entry.getValue() >= minPlays)
                .map(Map.Entry::getKey)
                .sorted((a, b) -> Long.compareUnsigned(mix(a), mix(b))).limit(wanted)
                .mapToInt(Integer::intValue).sorted().toArray();
        Map<Integer, List<Map<String, Object>>> recorded = new LinkedHashMap<>();
        for (int uid : chosen) {
            recorded.put(uid, new ArrayList<>());
        }

        Runs.withEngine(encoder, tracks, artists, retriever, ranker, candidates, (engine, clock) -> {
            for (int i = 0; i < events.count(); i++) {
                Event event = events.get(i);
                clock.advanceTo(event.ts());
                List<Map<String, Object>> plays = event.isPositiveListen() && event.ts() >= Runs.TEST_START
                        ? recorded.get(event.uid()) : null;
                if (plays != null && plays.size() < maxPlays) {
                    // Asked before the play itself is applied, as a live service would be.
                    Candidates found = engine.candidates(event.uid(), candidates);
                    Map<String, Object> play = new LinkedHashMap<>();
                    play.put("t", event.ts() - Runs.TEST_START);
                    play.put("track", event.item());
                    play.put("organic", event.organic());
                    play.put("retrieval", Arrays.copyOf(found.tracks(), Math.min(LIST, found.size())));
                    play.put("ranked", engine.recommend(event.uid(), LIST).tracks());
                    plays.add(play);
                }
                engine.accept(event);
            }
            return null;
        });

        List<Map<String, Object>> listeners = new ArrayList<>();
        for (Map.Entry<Integer, List<Map<String, Object>>> entry : recorded.entrySet()) {
            Map<String, Object> listener = new LinkedHashMap<>();
            listener.put("id", entry.getKey());
            listener.put("plays", entry.getValue());
            listeners.add(listener);
        }
        Map<String, Object> trace = new LinkedHashMap<>();
        trace.put("events", events.count());
        trace.put("tracks", tracks.count());
        trace.put("candidates", candidates);
        trace.put("trees", ranker.trees());
        trace.put("listSize", LIST);
        trace.put("listeners", listeners);
        Path out = Path.of(options.getOrDefault("--json", "build/demo/trace.json"));
        Json.write(out, trace);
        System.out.printf("%s: %d listeners, %d plays%n", out, listeners.size(),
                recorded.values().stream().mapToInt(List::size).sum());
    }

    private static long mix(long z) {
        z = (z + 0x9E3779B97F4A7C15L);
        z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
        z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
        return z ^ (z >>> 31);
    }
}
