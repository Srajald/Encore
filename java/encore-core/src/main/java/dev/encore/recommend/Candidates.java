package dev.encore.recommend;

/**
 * What retrieval found for one listener, with the features the ranker reads.
 *
 * @param tracks   track ids, best retrieval score first
 * @param scores   their retrieval scores
 * @param features one row per track, rows laid end to end
 * @param width    features per row
 */
public record Candidates(int[] tracks, float[] scores, float[] features, int width) {

    public static final Candidates EMPTY = new Candidates(new int[0], new float[0], new float[0], 0);

    public int size() {
        return tracks.length;
    }
}
