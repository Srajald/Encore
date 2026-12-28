package dev.encore.index;

import java.util.function.IntPredicate;

/** Scores every vector. Slow, but it is the ground truth the HNSW index is measured against. */
public final class ExactSearch {

    private ExactSearch() {
    }

    /** The k highest-scoring rows, best first. A null filter allows every row. */
    public static Hits search(TrackVectors tracks, float[] query, int k, IntPredicate allowed, Dot dot) {
        ScoreHeap worstOnTop = new ScoreHeap(false, k + 1);
        int dim = tracks.dim();
        for (int row = 0; row < tracks.count(); row++) {
            if (allowed != null && !allowed.test(row)) {
                continue;
            }
            float score = dot.dot(query, 0, tracks.data(), row * dim, dim);
            if (worstOnTop.size() < k) {
                worstOnTop.push(score, row);
            } else if (ScoreHeap.better(score, row, worstOnTop.topScore(), worstOnTop.topRow())) {
                worstOnTop.pop();
                worstOnTop.push(score, row);
            }
        }
        int n = worstOnTop.size();
        int[] rows = new int[n];
        float[] scores = new float[n];
        for (int i = n - 1; i >= 0; i--) {
            rows[i] = worstOnTop.topRow();
            scores[i] = worstOnTop.topScore();
            worstOnTop.pop();
        }
        return new Hits(rows, scores);
    }
}
