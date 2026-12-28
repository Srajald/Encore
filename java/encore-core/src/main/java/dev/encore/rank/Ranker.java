package dev.encore.rank;

/** The second stage: scores each candidate from its features. A higher score ranks earlier. */
public interface Ranker {

    /** How many features each candidate has. */
    int features();

    /**
     * @param features one row per candidate, rows laid end to end
     * @param rows     how many candidates
     * @param scores   receives one score per candidate
     */
    void score(float[] features, int rows, double[] scores);
}
