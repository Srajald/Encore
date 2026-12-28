package dev.encore.rank;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

import dev.encore.event.Event;
import dev.encore.features.ArtistMap;
import dev.encore.features.FeatureConfig;
import dev.encore.features.FeatureStore;
import dev.encore.time.SimulatedClock;
import java.util.Arrays;
import org.junit.jupiter.api.Test;

class CandidateFeaturesTest {

    private static final FeatureConfig CONFIG = new FeatureConfig(3, 1, 24);
    private static final ArtistMap ARTISTS = ArtistMap.of(new int[] {10, 11, 12}, new int[] {500, 500, 600});

    private final SimulatedClock clock = new SimulatedClock(0);
    private final FeatureStore store = new FeatureStore(clock, CONFIG, ARTISTS);
    private final CandidateFeatures features = new CandidateFeatures(CONFIG);

    private void play(int ts, int uid, int item) {
        clock.advanceTo(ts);
        store.apply(Event.listen(ts, uid, item, 100));
    }

    /** 0.9 to the power of (age in hours / hours per step), which is what a play of that age still weighs. */
    private static double weight(double ageSeconds, double hours) {
        return Math.pow(0.9, ageSeconds / 3600 / hours);
    }

    @Test
    void theFeatureListIsFixed() {
        // The ranker file names the features it was trained on, in this order. Changing the list
        // means logging and training again, so a change here should be deliberate.
        assertArrayEquals(new String[] {
            "retrieval_score", "retrieval_rank", "retrieval_score_gap", "listener_plays", "listener_recent_plays",
            "listener_idle_seconds", "track_plays", "track_recent_plays", "track_last_played_seconds",
            "artist_plays", "artist_share", "track_popularity_1h", "track_popularity_24h",
        }, features.names());
        assertEquals(13, features.count());
        assertEquals("track_popularity_0.5h", new CandidateFeatures(new FeatureConfig(3, 0.5)).names()[11]);
    }

    @Test
    void everyFeatureMatchesAHandComputedCase() {
        play(1000, 1, 10);
        play(2000, 1, 11);
        play(3000, 2, 10);
        play(4000, 1, 10);
        play(5000, 1, 12);   // listener 1's window of three now holds 11, 10, 12; the first play of 10 fell out
        clock.advanceTo(8600);

        int[] items = new int[3];
        int[] times = new int[3];
        int plays = store.recentPlays(1, items, times);
        int[] tracks = {10, 12, 13};
        float[] out = new float[3 * features.count()];
        features.fill(store, 1, items, times, plays, tracks, new float[] {5f, 3.5f, 1f}, out);

        float[] first = Arrays.copyOfRange(out, 0, 13);
        assertArrayEquals(new float[] {
            5f, 0f, 0f,       // retrieval: score, rank, gap to the best
            4f, 3f, 3600f,    // listener: all plays, plays in the window, seconds since the latest
            3f, 1f, 4600f,    // track 10: plays by anyone, by this listener in the window, seconds since
            3f, 0.75f,        // artist 500: listener 1 played 10, 11 and 10 again, three of their four plays
            (float) (weight(7600, 1) + weight(5600, 1) + weight(4600, 1)),
            (float) (weight(7600, 24) + weight(5600, 24) + weight(4600, 24)),
        }, first, 1e-6f);

        float[] second = Arrays.copyOfRange(out, 13, 26);
        assertArrayEquals(new float[] {3.5f, 1f, 1.5f, 4f, 3f, 3600f, 1f, 1f, 3600f, 1f, 0.25f,
            0.9f, (float) weight(3600, 24)}, second, 1e-6f);

        // Track 13 has never been played and has no known artist.
        float[] third = Arrays.copyOfRange(out, 26, 39);
        assertArrayEquals(new float[] {1f, 2f, 4f, 4f, 3f, 3600f, 0f, 0f, -1f, 0f, 0f, 0f, 0f}, third);
    }
}
