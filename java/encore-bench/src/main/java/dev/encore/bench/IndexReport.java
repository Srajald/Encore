package dev.encore.bench;

import dev.encore.index.Dot;
import dev.encore.index.ExactSearch;
import dev.encore.index.Hits;
import dev.encore.index.HnswIndex;
import dev.encore.index.TrackVectors;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Builds the index, then measures recall against exact search and search
 * latency for a range of ef values, and writes the table as Markdown.
 *
 * <pre>
 *   --vectors artifacts/track_vectors.bin --queries artifacts/sample_tastes.bin
 *   --synthetic 200000x64        use generated vectors instead of the two files
 *   --out docs/index-benchmark.md
 *   --save-index artifacts/hnsw.bin
 *   --json build/demo/index.json   the same figures for the demo page
 * </pre>
 */
public final class IndexReport {

    private static final int M = 16;
    private static final int EF_CONSTRUCTION = 200;
    private static final int K = 10;
    private static final int[] EF_VALUES = {10, 20, 40, 80, 160, 320};
    private static final int WARMUP_PASSES = 3;
    private static final int MEASURED_PASSES = 5;

    public static void main(String[] args) throws IOException {
        Map<String, String> options = new HashMap<>();
        for (int i = 0; i + 1 < args.length; i += 2) {
            options.put(args[i], args[i + 1]);
        }

        TrackVectors tracks;
        TrackVectors queries;
        String source;
        if (options.containsKey("--synthetic")) {
            String[] shape = options.get("--synthetic").split("x");
            tracks = Inputs.clustered(Integer.parseInt(shape[0]), Integer.parseInt(shape[1]), 1);
            queries = Inputs.clustered(1000, tracks.dim(), 2);
            source = "synthetic clustered vectors";
        } else {
            tracks = TrackVectors.load(Path.of(options.get("--vectors")));
            queries = TrackVectors.load(Path.of(options.get("--queries")));
            source = options.get("--vectors") + ", queries from " + options.get("--queries");
        }

        long started = System.nanoTime();
        HnswIndex built = HnswIndex.build(tracks, M, EF_CONSTRUCTION, 42, Dot.SCALAR);
        double buildSeconds = (System.nanoTime() - started) / 1e9;
        boolean keep = options.containsKey("--save-index");
        Path indexFile = keep ? Path.of(options.get("--save-index")) : Files.createTempFile("encore-hnsw", ".bin");
        built.save(indexFile);
        long indexBytes = Files.size(indexFile);

        float[][] query = new float[queries.count()][];
        Hits[] truth = new Hits[queries.count()];
        started = System.nanoTime();
        for (int q = 0; q < query.length; q++) {
            query[q] = queries.vector(q);
            truth[q] = ExactSearch.search(tracks, query[q], K, null, Dot.SCALAR);
        }
        double exactMicros = (System.nanoTime() - started) / 1e3 / query.length;

        List<String> lines = new ArrayList<>(List.of(
                "# Index benchmark",
                "",
                String.format(Locale.ROOT, "- Vectors: %,d of length %d (%s)", tracks.count(), tracks.dim(), source),
                String.format(Locale.ROOT, "- Queries: %,d, top %d each, one thread", query.length, K),
                String.format(Locale.ROOT, "- Index: M = %d, efConstruction = %d, built in %.1f s on one thread, %.1f MB on disk",
                        M, EF_CONSTRUCTION, buildSeconds, indexBytes / 1e6),
                String.format(Locale.ROOT, "- Exact search for comparison: %.0f µs per query", exactMicros),
                String.format(Locale.ROOT, "- Machine: %d cores, %s, Java %s", Runtime.getRuntime().availableProcessors(),
                        System.getProperty("os.arch"), System.getProperty("java.version")),
                "",
                "| Dot product | ef | Recall@10 | Mean µs | p50 µs | p99 µs |",
                "| --- | --- | --- | --- | --- | --- |"));

        Map<String, Object> curves = new LinkedHashMap<>();
        for (Map.Entry<String, Dot> entry : Inputs.dots().entrySet()) {
            HnswIndex index = HnswIndex.load(indexFile, entry.getValue());
            List<Map<String, Object>> curve = new ArrayList<>();
            curves.put(entry.getKey(), curve);
            for (int ef : EF_VALUES) {
                double hits = 0;
                long[] nanos = new long[MEASURED_PASSES * query.length];
                for (int pass = -WARMUP_PASSES; pass < MEASURED_PASSES; pass++) {
                    for (int q = 0; q < query.length; q++) {
                        long t = System.nanoTime();
                        Hits found = index.search(query[q], K, ef, null);
                        long elapsed = System.nanoTime() - t;
                        if (pass >= 0) {
                            nanos[pass * query.length + q] = elapsed;
                        }
                        if (pass == 0) {
                            hits += overlap(found, truth[q]);
                        }
                    }
                }
                Arrays.sort(nanos);
                double recall = hits / (query.length * (double) K);
                double meanMicros = Arrays.stream(nanos).average().orElse(0) / 1e3;
                double p99Micros = nanos[(int) (nanos.length * 0.99)] / 1e3;
                lines.add(String.format(Locale.ROOT, "| %s | %d | %.4f | %.1f | %.1f | %.1f |", entry.getKey(), ef,
                        recall, meanMicros, nanos[nanos.length / 2] / 1e3, p99Micros));
                Map<String, Object> point = new LinkedHashMap<>();
                point.put("ef", ef);
                point.put("recall", recall);
                point.put("meanMicros", meanMicros);
                point.put("p99Micros", p99Micros);
                curve.add(point);
            }
        }
        if (!keep) {
            Files.delete(indexFile);
        }

        String report = String.join("\n", lines) + "\n";
        new PrintStream(System.out, true, StandardCharsets.UTF_8).print(report);
        if (options.containsKey("--out")) {
            Files.writeString(Path.of(options.get("--out")), report);
        }
        if (options.containsKey("--json")) {
            Map<String, Object> json = new LinkedHashMap<>();
            json.put("vectors", tracks.count());
            json.put("dim", tracks.dim());
            json.put("queries", query.length);
            json.put("k", K);
            json.put("exactMicros", exactMicros);
            json.put("machine", Runtime.getRuntime().availableProcessors() + " cores, "
                    + System.getProperty("os.arch") + ", Java " + System.getProperty("java.version"));
            json.put("curves", curves);
            Json.write(Path.of(options.get("--json")), json);
        }
    }

    private static int overlap(Hits found, Hits truth) {
        int count = 0;
        for (int row : found.rows()) {
            for (int wanted : truth.rows()) {
                if (row == wanted) {
                    count++;
                    break;
                }
            }
        }
        return count;
    }
}
