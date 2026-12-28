package dev.encore.index;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.function.IntPredicate;
import org.junit.jupiter.api.Test;

class HnswIndexTest {

    private static final int DIM = 32;
    private static final int K = 10;
    private static final TrackVectors TRACKS = TestData.clustered(6000, DIM, 1);
    private static final TrackVectors QUERIES = TestData.clustered(200, DIM, 2);
    private static final HnswIndex INDEX = HnswIndex.build(TRACKS, 16, 200, 42, Dot.SCALAR);

    private static double meanRecall(HnswIndex index, TrackVectors tracks, int ef, IntPredicate allowed) {
        double total = 0;
        for (int q = 0; q < QUERIES.count(); q++) {
            float[] query = QUERIES.vector(q);
            Hits truth = ExactSearch.search(tracks, query, K, allowed, Dot.SCALAR);
            total += TestData.recall(index.search(query, K, ef, allowed), truth);
        }
        return total / QUERIES.count();
    }

    @Test
    void findsNearlyEverythingExactSearchFinds() {
        assertTrue(meanRecall(INDEX, TRACKS, 100, null) >= 0.95);
    }

    @Test
    void resultsAreBestFirstWithTrueScores() {
        float[] query = QUERIES.vector(0);
        Hits hits = INDEX.search(query, K, 100, null);
        assertEquals(K, hits.size());
        for (int i = 0; i < hits.size(); i++) {
            float expected = Dot.SCALAR.dot(query, 0, TRACKS.data(), hits.rows()[i] * DIM, DIM);
            assertEquals(expected, hits.scores()[i]);
            assertTrue(i == 0 || hits.scores()[i - 1] >= hits.scores()[i]);
            assertEquals(TRACKS.ids()[hits.rows()[i]], INDEX.trackId(hits.rows()[i]));
        }
    }

    @Test
    void filteredRowsAreNeverReturned() {
        IntPredicate evenRows = row -> row % 2 == 0;
        for (int q = 0; q < 20; q++) {
            Hits hits = INDEX.search(QUERIES.vector(q), K, 100, evenRows);
            assertEquals(K, hits.size());
            for (int row : hits.rows()) {
                assertEquals(0, row % 2);
            }
        }
        assertTrue(meanRecall(INDEX, TRACKS, 100, evenRows) >= 0.95);
    }

    @Test
    void vectorsAddedAfterTheFirstBuildAreFound() {
        int first = 5000;
        HnswIndex index = new HnswIndex(DIM, 16, 200, 42, Dot.SCALAR);
        for (int row = 0; row < TRACKS.count(); row++) {
            if (row == first) {
                index.search(QUERIES.vector(0), K, 100, null);   // searching between adds is allowed
            }
            assertEquals(row, index.add(TRACKS.ids()[row], TRACKS.vector(row)));
        }
        assertEquals(TRACKS.count(), index.size());
        IntPredicate addedLater = row -> row >= first;
        assertTrue(meanRecall(index, TRACKS, 100, addedLater) >= 0.95);
    }

    @Test
    void sameInputGivesTheSameIndexAndItSurvivesSaveAndLoad() throws IOException {
        Path a = Files.createTempFile("encore-index", ".bin");
        Path b = Files.createTempFile("encore-index", ".bin");
        try {
            INDEX.save(a);
            HnswIndex.build(TRACKS, 16, 200, 42, Dot.SCALAR).save(b);
            assertArrayEquals(Files.readAllBytes(a), Files.readAllBytes(b));

            HnswIndex loaded = HnswIndex.load(a, Dot.SCALAR);
            assertEquals(INDEX.size(), loaded.size());
            for (int q = 0; q < 50; q++) {
                Hits expected = INDEX.search(QUERIES.vector(q), K, 50, null);
                Hits actual = loaded.search(QUERIES.vector(q), K, 50, null);
                assertArrayEquals(expected.rows(), actual.rows());
                assertArrayEquals(expected.scores(), actual.scores());
            }
            int row = loaded.add(7, QUERIES.vector(0));   // a loaded index still accepts new vectors
            assertEquals(INDEX.size(), row);
        } finally {
            Files.deleteIfExists(a);
            Files.deleteIfExists(b);
        }
    }
}
