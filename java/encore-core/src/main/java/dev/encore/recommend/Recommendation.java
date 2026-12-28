package dev.encore.recommend;

/** Track ids, best first, with their scores. */
public record Recommendation(int[] tracks, float[] scores) {

    public static final Recommendation EMPTY = new Recommendation(new int[0], new float[0]);
}
