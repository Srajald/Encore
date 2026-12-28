package dev.encore.replay;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import dev.encore.TestFiles;
import dev.encore.event.Event;
import dev.encore.event.EventFile;
import dev.encore.rank.FeatureLog;
import dev.encore.recommend.Engine;
import dev.encore.recommend.TestWorld;
import dev.encore.time.SimulatedClock;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import org.junit.jupiter.api.Test;

class TrainingLogTest {

    private static final int DAY = 1000;
    private static final int GAP = 100;
    private static final int FIRST_DAY = 2000;

    /** Two days are logged, starting at 2000 and 3000. Each sees events older than its start minus the gap. */
    private static final Event[] EVENTS = {
        Event.listen(10, 1, 100, 100),
        Event.listen(20, 1, 101, 100),
        Event.listen(1950, 1, 105, 100),   // inside the first day's gap: day one must not know about it
        Event.listen(2500, 2, 110, 100),   // during day one: listener 2 is known from day two on
        Event.listen(2950, 2, 111, 100),   // inside the second day's gap
        Event.listen(3500, 1, 100, 100),   // during day two: a label, never a feature
    };

    private static TrainingLog.Result write(Path dir, String name, int oneIn) throws IOException {
        Path file = dir.resolve("events.bin");
        TestFiles.writeEvents(file, EVENTS);
        Path state = Files.createTempDirectory(dir, "state");
        SimulatedClock clock = new SimulatedClock(0);
        try (Engine engine = TestWorld.engine(state, clock, 0);
             FeatureLog log = FeatureLog.create(dir.resolve(name), engine.featureNames(), GAP, DAY, 4)) {
            return new TrainingLog(EventFile.open(file), engine, clock, FIRST_DAY, 2, DAY, GAP, 4, oneIn).run(log);
        }
    }

    @Test
    void eachDayLogsWhatWasKnownBeforeItsGap() throws IOException {
        Path dir = TestFiles.tempDir();
        try {
            TrainingLog.Result result = write(dir, "features.bin", 1);
            assertEquals(3, result.requests());
            assertEquals(12, result.rows());

            FeatureLog.Rows rows = FeatureLog.read(dir.resolve("features.bin"), 100);
            int width = rows.names().length;
            assertEquals(GAP, rows.gap());
            assertEquals(DAY, rows.labelSeconds());
            assertArrayEquals(new int[] {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2}, rows.request());
            assertArrayEquals(new int[] {1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2}, rows.uid());
            assertArrayEquals(new int[] {2000, 2000, 2000, 2000, 3000, 3000, 3000, 3000, 3000, 3000, 3000, 3000},
                    rows.ts());

            // Day one: listener 1 has played 100 then 101. The play of 105 at 1950 is not visible yet.
            assertArrayEquals(new int[] {101, 100, 102, 103},
                    Arrays.copyOfRange(rows.track(), 0, 4));
            assertEquals(2f, rows.features()[TestWorld.feature("listener_plays")]);
            assertEquals(1980f, rows.features()[TestWorld.feature("listener_idle_seconds")]);

            // Day two: 105 is now the latest play. Listener 2 has one visible play; 111 is inside the gap.
            assertArrayEquals(new int[] {105, 101, 100, 102},
                    Arrays.copyOfRange(rows.track(), 4, 8));
            assertEquals(3f, rows.features()[4 * width + TestWorld.feature("listener_plays")]);
            assertEquals(110, rows.track()[8]);
            assertEquals(1f, rows.features()[8 * width + TestWorld.feature("listener_plays")]);
            assertEquals(500f, rows.features()[8 * width + TestWorld.feature("listener_idle_seconds")]);
        } finally {
            TestFiles.delete(dir);
        }
    }

    @Test
    void twoRunsWriteIdenticalLogs() throws IOException {
        Path dir = TestFiles.tempDir();
        try {
            TrainingLog.Result first = write(dir, "first.bin", 1);
            TrainingLog.Result second = write(dir, "second.bin", 1);
            assertEquals(first, second);
            assertEquals(-1, Files.mismatch(dir.resolve("first.bin"), dir.resolve("second.bin")));
        } finally {
            TestFiles.delete(dir);
        }
    }

    @Test
    void samplingAsksFewerListenersAndIsRepeatable() throws IOException {
        Path dir = TestFiles.tempDir();
        try {
            TrainingLog.Result sampled = write(dir, "sampled.bin", 2);
            assertEquals(sampled, write(dir, "again.bin", 2));
            assertTrue(sampled.requests() < 3);
        } finally {
            TestFiles.delete(dir);
        }
    }
}
