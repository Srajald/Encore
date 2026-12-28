package dev.encore.index;

import java.util.Random;

/** Clustered vectors with varying lengths, a rough stand-in for trained track vectors. */
final class TestData {

    private TestData() {
    }

    static TrackVectors clustered(int count, int dim, long seed) {
        Random random = new Random(seed);
        float[][] centres = new float[32][dim];
        for (float[] centre : centres) {
            for (int d = 0; d < dim; d++) {
                centre[d] = (float) random.nextGaussian();
            }
        }
        int[] ids = new int[count];
        float[] data = new float[count * dim];
        for (int row = 0; row < count; row++) {
            ids[row] = 1000 + row;
            float[] centre = centres[random.nextInt(centres.length)];
            float length = (float) Math.exp(0.3 * random.nextGaussian());
            for (int d = 0; d < dim; d++) {
                data[row * dim + d] = length * (centre[d] + 0.5f * (float) random.nextGaussian());
            }
        }
        return new TrackVectors(ids, data, dim);
    }

    static double recall(Hits found, Hits truth) {
        int hit = 0;
        for (int row : found.rows()) {
            for (int wanted : truth.rows()) {
                if (row == wanted) {
                    hit++;
                    break;
                }
            }
        }
        return (double) hit / truth.size();
    }
}
