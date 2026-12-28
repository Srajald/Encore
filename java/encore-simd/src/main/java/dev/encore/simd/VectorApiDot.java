package dev.encore.simd;

import dev.encore.index.Dot;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * Dot product on SIMD registers through Java's Vector API. The API is still an
 * incubator module, so this class lives in its own Maven module and the JVM
 * needs {@code --add-modules jdk.incubator.vector} to load it.
 */
public final class VectorApiDot implements Dot {

    private static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_PREFERRED;

    @Override
    public float dot(float[] a, int aOffset, float[] b, int bOffset, int dim) {
        FloatVector sum = FloatVector.zero(SPECIES);
        int i = 0;
        for (int bound = SPECIES.loopBound(dim); i < bound; i += SPECIES.length()) {
            FloatVector va = FloatVector.fromArray(SPECIES, a, aOffset + i);
            FloatVector vb = FloatVector.fromArray(SPECIES, b, bOffset + i);
            sum = va.fma(vb, sum);
        }
        float total = sum.reduceLanes(VectorOperators.ADD);
        for (; i < dim; i++) {
            total += a[aOffset + i] * b[bOffset + i];
        }
        return total;
    }
}
