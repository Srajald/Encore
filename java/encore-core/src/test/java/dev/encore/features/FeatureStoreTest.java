package dev.encore.features;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import dev.encore.event.Event;
import dev.encore.time.Clock;
import dev.encore.time.ClockViolationException;
import dev.encore.time.SimulatedClock;
import java.util.Arrays;
import org.junit.jupiter.api.Test;

class FeatureStoreTest {

    private static final ArtistMap ARTISTS = ArtistMap.of(new int[] {10, 11, 12}, new int[] {500, 500, 600});

    private final SimulatedClock clock = new SimulatedClock(0);
    private final FeatureStore store = new FeatureStore(clock, new FeatureConfig(3, 1, 24), ARTISTS);

    private void play(int ts, int uid, int item) {
        clock.advanceTo(ts);
        store.apply(Event.listen(ts, uid, item, 100));
    }

    private int[] recent(int uid, int capacity) {
        int[] items = new int[capacity];
        int n = store.recentPlays(uid, items, new int[capacity]);
        return Arrays.copyOf(items, n);
    }

    @Test
    void recentPlaysKeepTheWindowOldestFirst() {
        play(10, 1, 10);
        play(20, 1, 11);
        assertArrayEquals(new int[] {10, 11}, recent(1, 8));
        play(30, 1, 12);
        play(40, 1, 10);
        assertArrayEquals(new int[] {11, 12, 10}, recent(1, 8));
        assertArrayEquals(new int[] {12, 10}, recent(1, 2));
        assertArrayEquals(new int[0], recent(2, 8));
        assertEquals(4, store.listenerPlays(1));
        assertEquals(40, store.lastPlayedAt(1, 10));
        assertEquals(20, store.lastPlayedAt(1, 11));
        assertEquals(-1, store.lastPlayedAt(1, 99));
    }

    @Test
    void onlyPositiveListensChangeFeatures() {
        clock.advanceTo(100);
        store.apply(Event.listen(10, 1, 10, 49));
        store.apply(new Event(20, 1, 10, 0, 0, Event.LIKE, true));
        assertEquals(0, store.trackPlays(10));
        assertEquals(0, store.listenerPlays(1));
        store.apply(Event.listen(30, 1, 10, 50));
        assertEquals(1, store.trackPlays(10));
        assertEquals(3, store.applied());
        assertEquals(30, store.appliedThrough());
    }

    @Test
    void popularityDecaysTenPercentPerHorizon() {
        play(0, 1, 10);
        play(3600, 2, 10);
        assertEquals(2, store.trackPlays(10));
        assertEquals(1.9, store.trackPopularity(10, 0), 1e-12);            // one hour at 10% per hour
        clock.advanceTo(7200);
        assertEquals(1.9 * 0.9, store.trackPopularity(10, 0), 1e-12);
        assertEquals(Math.pow(0.9, 2.0 / 24) + Math.pow(0.9, 1.0 / 24), store.trackPopularity(10, 1), 1e-12);
        assertEquals(0.0, store.trackPopularity(99, 0), 0.0);
    }

    @Test
    void artistPlaysAreCountedPerListener() {
        play(10, 1, 10);
        play(20, 1, 11);
        play(30, 1, 12);
        play(40, 2, 10);
        play(50, 1, 99);   // a track with no known artist
        assertEquals(2, store.artistPlays(1, 10));
        assertEquals(2, store.artistPlays(1, 11));
        assertEquals(1, store.artistPlays(1, 12));
        assertEquals(1, store.artistPlays(2, 11));
        assertEquals(0, store.artistPlays(1, 99));
    }

    @Test
    void anEventFromTheFutureIsRefused() {
        clock.advanceTo(100);
        assertThrows(ClockViolationException.class, () -> store.apply(Event.listen(101, 1, 10, 100)));
        assertEquals(0, store.applied());
    }

    @Test
    void anEventOlderThanTheNewestAppliedIsRefused() {
        play(100, 1, 10);
        assertThrows(ClockViolationException.class, () -> store.apply(Event.listen(99, 1, 11, 100)));
        store.apply(Event.listen(100, 1, 11, 100));   // the same timestamp is fine
        assertEquals(2, store.applied());
    }

    @Test
    void aReadBehindTheNewestEventIsRefused() {
        long[] time = {100};
        Clock rewindable = () -> time[0];
        FeatureStore ahead = new FeatureStore(rewindable, new FeatureConfig(3, 1), ARTISTS);
        ahead.apply(Event.listen(100, 1, 10, 100));
        time[0] = 99;   // a reader that believes it is earlier than the newest event
        assertThrows(ClockViolationException.class, () -> ahead.recentPlays(1, new int[3], new int[3]));
        assertThrows(ClockViolationException.class, () -> ahead.trackPopularity(10, 0));
        assertThrows(ClockViolationException.class, () -> ahead.artistPlays(1, 10));
    }

    @Test
    void theClockNeverRunsBackwards() {
        clock.advanceTo(50);
        assertThrows(ClockViolationException.class, () -> clock.advanceTo(49));
    }
}
