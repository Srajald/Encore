package dev.encore.index;

/** Dot product of two vectors that live inside larger arrays. */
public interface Dot {

    float dot(float[] a, int aOffset, float[] b, int bOffset, int dim);

    /** Plain Java. Four running sums let the CPU overlap the multiplications. */
    Dot SCALAR = (a, aOffset, b, bOffset, dim) -> {
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        int i = 0;
        for (; i + 3 < dim; i += 4) {
            s0 += a[aOffset + i] * b[bOffset + i];
            s1 += a[aOffset + i + 1] * b[bOffset + i + 1];
            s2 += a[aOffset + i + 2] * b[bOffset + i + 2];
            s3 += a[aOffset + i + 3] * b[bOffset + i + 3];
        }
        for (; i < dim; i++) {
            s0 += a[aOffset + i] * b[bOffset + i];
        }
        return (s0 + s1) + (s2 + s3);
    };
}
