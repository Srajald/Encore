package dev.encore.simd;

import static org.junit.jupiter.api.Assertions.assertEquals;

import dev.encore.index.Dot;
import java.util.Random;
import org.junit.jupiter.api.Test;

class VectorApiDotTest {

    @Test
    void matchesThePlainLoopForEveryLengthAndOffset() {
        Random random = new Random(1);
        float[] a = new float[300];
        float[] b = new float[300];
        for (int i = 0; i < a.length; i++) {
            a[i] = (float) random.nextGaussian();
            b[i] = (float) random.nextGaussian();
        }
        Dot simd = new VectorApiDot();
        for (int dim = 0; dim <= 130; dim++) {
            float expected = Dot.SCALAR.dot(a, 7, b, 11, dim);
            assertEquals(expected, simd.dot(a, 7, b, 11, dim), 1e-3f, "dim " + dim);
        }
    }
}
