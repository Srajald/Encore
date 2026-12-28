package dev.encore.bench;

import dev.encore.index.Dot;
import dev.encore.index.Hits;
import dev.encore.index.HnswIndex;
import dev.encore.index.TrackVectors;
import java.io.IOException;
import java.nio.file.Path;
import java.util.concurrent.TimeUnit;
import org.openjdk.jmh.annotations.Benchmark;
import org.openjdk.jmh.annotations.BenchmarkMode;
import org.openjdk.jmh.annotations.Fork;
import org.openjdk.jmh.annotations.Measurement;
import org.openjdk.jmh.annotations.Mode;
import org.openjdk.jmh.annotations.OutputTimeUnit;
import org.openjdk.jmh.annotations.Param;
import org.openjdk.jmh.annotations.Scope;
import org.openjdk.jmh.annotations.Setup;
import org.openjdk.jmh.annotations.State;
import org.openjdk.jmh.annotations.Warmup;

/**
 * Search latency percentiles under JMH. By default it runs on generated
 * vectors; pass -Dencore.index and -Dencore.queries (after the jar name, as
 * -jvmArgsAppend) to use an index saved by IndexReport and exported taste vectors.
 */
@State(Scope.Benchmark)
@BenchmarkMode(Mode.SampleTime)
@OutputTimeUnit(TimeUnit.MICROSECONDS)
@Warmup(iterations = 3, time = 2)
@Measurement(iterations = 5, time = 2)
@Fork(value = 1, jvmArgsAppend = "--add-modules=jdk.incubator.vector")
public class SearchBenchmark {

    @Param({"20", "80", "320"})
    public int ef;

    @Param({"plain loop", "Vector API"})
    public String dot;

    private HnswIndex index;
    private float[][] queries;
    private int next;

    @Setup
    public void load() throws IOException {
        Dot chosen = Inputs.dots().get(dot);
        if (chosen == null) {
            throw new IllegalStateException(dot + " is not available in this JVM");
        }
        String saved = System.getProperty("encore.index");
        TrackVectors tastes;
        if (saved != null) {
            index = HnswIndex.load(Path.of(saved), chosen);
            tastes = TrackVectors.load(Path.of(System.getProperty("encore.queries")));
        } else {
            index = HnswIndex.build(Inputs.clustered(100_000, 64, 1), 16, 200, 42, chosen);
            tastes = Inputs.clustered(1000, 64, 2);
        }
        queries = new float[tastes.count()][];
        for (int q = 0; q < queries.length; q++) {
            queries[q] = tastes.vector(q);
        }
    }

    @Benchmark
    public Hits search() {
        float[] query = queries[next];
        next = (next + 1) % queries.length;
        return index.search(query, 10, ef, null);
    }
}
