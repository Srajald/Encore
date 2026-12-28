package dev.encore.index;

import java.util.Arrays;

/**
 * Binary heap of (score, row) pairs on primitive arrays, so searches allocate nothing.
 * A higher score is better; equal scores are ordered by row, which makes every
 * search and every build fully deterministic.
 */
final class ScoreHeap {

    private final boolean bestOnTop;
    private float[] scores;
    private int[] rows;
    private int size;

    ScoreHeap(boolean bestOnTop, int capacity) {
        this.bestOnTop = bestOnTop;
        this.scores = new float[capacity];
        this.rows = new int[capacity];
    }

    static boolean better(float scoreA, int rowA, float scoreB, int rowB) {
        return scoreA != scoreB ? scoreA > scoreB : rowA < rowB;
    }

    void clear() {
        size = 0;
    }

    int size() {
        return size;
    }

    boolean isEmpty() {
        return size == 0;
    }

    float topScore() {
        return scores[0];
    }

    int topRow() {
        return rows[0];
    }

    void push(float score, int row) {
        if (size == scores.length) {
            scores = Arrays.copyOf(scores, size * 2);
            rows = Arrays.copyOf(rows, size * 2);
        }
        int i = size++;
        while (i > 0) {
            int parent = (i - 1) >>> 1;
            if (!above(score, row, scores[parent], rows[parent])) {
                break;
            }
            scores[i] = scores[parent];
            rows[i] = rows[parent];
            i = parent;
        }
        scores[i] = score;
        rows[i] = row;
    }

    void pop() {
        float score = scores[--size];
        int row = rows[size];
        int i = 0;
        while (true) {
            int child = 2 * i + 1;
            if (child >= size) {
                break;
            }
            if (child + 1 < size && above(scores[child + 1], rows[child + 1], scores[child], rows[child])) {
                child++;
            }
            if (!above(scores[child], rows[child], score, row)) {
                break;
            }
            scores[i] = scores[child];
            rows[i] = rows[child];
            i = child;
        }
        scores[i] = score;
        rows[i] = row;
    }

    private boolean above(float scoreA, int rowA, float scoreB, int rowB) {
        return bestOnTop ? better(scoreA, rowA, scoreB, rowB) : better(scoreB, rowB, scoreA, rowA);
    }
}
