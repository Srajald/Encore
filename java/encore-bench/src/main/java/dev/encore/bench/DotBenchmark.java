package dev.encore.bench;

import dev.encore.index.Dot;
import java.util.Random;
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

/** One dot product of track-vector length: the plain loop against the Vector API. */
@State(Scope.Benchmark)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.NANOSECONDS)
@Warmup(iterations = 3, time = 1)
@Measurement(iterations = 5, time = 1)
@Fork(value = 1, jvmArgsAppend = "--add-modules=jdk.incubator.vector")
public class DotBenchmark {

    @Param({"64"})
    public int dim;

    @Param({"plain loop", "Vector API"})
    public String dot;

    private Dot chosen;
    private float[] a;
    private float[] b;

    @Setup
    public void fill() {
        chosen = Inputs.dots().get(dot);
        if (chosen == null) {
            throw new IllegalStateException(dot + " is not available in this JVM");
        }
        Random random = new Random(1);
        a = new float[dim];
        b = new float[dim];
        for (int i = 0; i < dim; i++) {
            a[i] = (float) random.nextGaussian();
            b[i] = (float) random.nextGaussian();
        }
    }

    @Benchmark
    public float dot() {
        return chosen.dot(a, 0, b, 0, dim);
    }
}
