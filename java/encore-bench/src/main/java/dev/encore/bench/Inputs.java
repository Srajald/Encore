package dev.encore.bench;

import dev.encore.index.Dot;
import dev.encore.index.TrackVectors;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;

/** Shared by the report and the JMH benchmarks: dot products to compare, and stand-in data. */
final class Inputs {

    private Inputs() {
    }

    /** The plain loop, plus the Vector API version when the JVM was started with its module. */
    static Map<String, Dot> dots() {
        Map<String, Dot> dots = new LinkedHashMap<>();
        dots.put("plain loop", Dot.SCALAR);
        try {
            dots.put("Vector API", (Dot) Class.forName("dev.encore.simd.VectorApiDot")
                    .getDeclaredConstructor().newInstance());
        } catch (ReflectiveOperationException | LinkageError e) {
            System.err.println("Vector API not available; start the JVM with --add-modules jdk.incubator.vector");
        }
        return dots;
    }

    /** Clustered vectors of varying length, used when no exported vectors are given. */
    static TrackVectors clustered(int count, int dim, long seed) {
        Random centreRandom = new Random(7);
        float[][] centres = new float[256][dim];
        for (float[] centre : centres) {
            for (int d = 0; d < dim; d++) {
                centre[d] = (float) centreRandom.nextGaussian();
            }
        }
        Random random = new Random(seed);
        int[] ids = new int[count];
        float[] data = new float[count * dim];
        for (int row = 0; row < count; row++) {
            ids[row] = row;
            float[] centre = centres[random.nextInt(centres.length)];
            float length = (float) Math.exp(0.3 * random.nextGaussian());
            for (int d = 0; d < dim; d++) {
                data[row * dim + d] = length * (centre[d] + 0.5f * (float) random.nextGaussian());
            }
        }
        return new TrackVectors(ids, data, dim);
    }
}
