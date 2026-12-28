package dev.encore.features;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import dev.encore.TestFiles;
import dev.encore.event.Event;
import dev.encore.log.EventLog;
import dev.encore.time.SimulatedClock;
import java.io.IOException;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.List;
import java.util.Random;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;

class DurableStoreTest {

    private static final FeatureConfig CONFIG = new FeatureConfig(20, 1, 24);
    private static final long SEGMENT = 16 + 1000 * EventLog.RECORD_BYTES;
    private static final ArtistMap ARTISTS;

    static {
        int[] tracks = new int[400];
        int[] artistIds = new int[400];
        for (int i = 0; i < tracks.length; i++) {
            tracks[i] = i;
            artistIds[i] = i / 8;
        }
        ARTISTS = ArtistMap.of(tracks, artistIds);
    }

    /** A time-ordered stream with every event type, short listens, and tracks without an artist. */
    private static Event[] events(int count) {
        Random random = new Random(3);
        Event[] events = new Event[count];
        int ts = 0;
        for (int i = 0; i < count; i++) {
            ts += random.nextInt(4) * 5;
            int type = random.nextInt(10) < 8 ? Event.LISTEN : 1 + random.nextInt(4);
            events[i] = new Event(ts, random.nextInt(60), random.nextInt(500), 200,
                    type == Event.LISTEN ? 1 + random.nextInt(100) : 0, type, random.nextBoolean());
        }
        return events;
    }

    private static DurableStore open(Path dir, SimulatedClock clock) throws IOException {
        return DurableStore.open(dir, clock, CONFIG, ARTISTS, SEGMENT);
    }

    /** The state hash of a plain in-memory store after the first n events. */
    private static long expectedHash(Event[] events, int n) {
        SimulatedClock clock = new SimulatedClock(0);
        FeatureStore store = new FeatureStore(clock, CONFIG, ARTISTS);
        for (int i = 0; i < n; i++) {
            clock.advanceTo(events[i].ts());
            store.apply(events[i]);
        }
        return store.stateHash();
    }

    private static void accept(DurableStore store, SimulatedClock clock, Event[] events, int from, int to)
            throws IOException {
        for (int i = from; i < to; i++) {
            clock.advanceTo(events[i].ts());
            assertEquals(i, store.accept(events[i]));
        }
    }

    private static List<Path> files(Path dir) throws IOException {
        try (Stream<Path> files = Files.list(dir)) {
            return files.sorted().toList();
        }
    }

    @Test
    void aStoreRebuiltFromTheLogEqualsTheOneThatWasRunning() throws IOException {
        Event[] events = events(5000);
        Path dir = TestFiles.tempDir();
        try {
            SimulatedClock clock = new SimulatedClock(0);
            long running;
            try (DurableStore store = open(dir, clock)) {
                accept(store, clock, events, 0, events.length);
                running = store.features().stateHash();
            }
            assertEquals(expectedHash(events, events.length), running);
            try (DurableStore rebuilt = open(dir, new SimulatedClock(0))) {
                assertEquals(events.length, rebuilt.features().applied());
                assertEquals(running, rebuilt.features().stateHash());
            }
        } finally {
            TestFiles.delete(dir);
        }
    }

    @Test
    void aSnapshotPlusTheLogAfterItGivesTheSameState() throws IOException {
        Event[] events = events(5000);
        Path dir = TestFiles.tempDir();
        try {
            SimulatedClock clock = new SimulatedClock(0);
            long running;
            try (DurableStore store = open(dir, clock)) {
                accept(store, clock, events, 0, 1500);
                store.checkpoint();
                accept(store, clock, events, 1500, 3000);
                store.checkpoint();
                accept(store, clock, events, 3000, 4000);
                store.checkpoint();
                accept(store, clock, events, 4000, events.length);
                running = store.features().stateHash();
            }
            assertEquals(2, files(dir.resolve("snapshots")).size());   // only the two newest are kept
            SimulatedClock later = new SimulatedClock(0);
            try (DurableStore restored = open(dir, later)) {
                assertEquals(running, restored.features().stateHash());
                later.advanceTo(events[events.length - 1].ts());
                assertEquals(expectedHash(events, events.length), restored.features().stateHash());
                assertEquals(events.length, restored.accept(events[events.length - 1]));   // and it keeps going
            }
        } finally {
            TestFiles.delete(dir);
        }
    }

    @Test
    void afterACrashTheStateIsThatOfTheLastCompleteRecord() throws IOException {
        Event[] events = events(2500);
        Path dir = TestFiles.tempDir();
        try {
            SimulatedClock clock = new SimulatedClock(0);
            try (DurableStore store = open(dir, clock)) {
                accept(store, clock, events, 0, 1200);
                store.checkpoint();
                accept(store, clock, events, 1200, events.length);
            }
            List<Path> segments = files(dir.resolve("log"));
            try (FileChannel last = FileChannel.open(segments.get(segments.size() - 1), StandardOpenOption.WRITE)) {
                last.truncate(last.size() - EventLog.RECORD_BYTES - 5);   // lose one record and tear the next
            }
            try (DurableStore recovered = open(dir, new SimulatedClock(0))) {
                assertEquals(events.length - 2, recovered.features().applied());
                assertEquals(expectedHash(events, events.length - 2), recovered.features().stateHash());
            }
        } finally {
            TestFiles.delete(dir);
        }
    }

    @Test
    void aDamagedSnapshotFallsBackToAnOlderOneOrTheWholeLog() throws IOException {
        Event[] events = events(3000);
        Path dir = TestFiles.tempDir();
        try {
            SimulatedClock clock = new SimulatedClock(0);
            long running;
            try (DurableStore store = open(dir, clock)) {
                accept(store, clock, events, 0, 1000);
                store.checkpoint();
                accept(store, clock, events, 1000, 2000);
                store.checkpoint();
                accept(store, clock, events, 2000, events.length);
                running = store.features().stateHash();
            }
            for (Path snapshot : files(dir.resolve("snapshots"))) {
                byte[] bytes = Files.readAllBytes(snapshot);
                bytes[bytes.length / 2] ^= 0x55;
                Files.write(snapshot, bytes);
                try (DurableStore restored = open(dir, new SimulatedClock(0))) {
                    assertEquals(running, restored.features().stateHash());
                }
            }
            assertTrue(files(dir.resolve("snapshots")).size() == 2);
        } finally {
            TestFiles.delete(dir);
        }
    }
}
