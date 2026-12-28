package dev.encore.index;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

import org.junit.jupiter.api.Test;

class ExactSearchTest {

    private static final TrackVectors TRACKS = new TrackVectors(
            new int[] {10, 11, 12, 13},
            new float[] {1, 0, 0, 2, 3, 0, 3, 0},
            2);

    @Test
    void ranksByDotProductAndBreaksTiesByRow() {
        Hits hits = ExactSearch.search(TRACKS, new float[] {1, 0}, 3, null, Dot.SCALAR);
        assertArrayEquals(new int[] {2, 3, 0}, hits.rows());
        assertArrayEquals(new float[] {3, 3, 1}, hits.scores());
    }

    @Test
    void skipsRowsTheFilterRejects() {
        Hits hits = ExactSearch.search(TRACKS, new float[] {1, 0}, 3, row -> row != 2, Dot.SCALAR);
        assertArrayEquals(new int[] {3, 0, 1}, hits.rows());
    }
}
