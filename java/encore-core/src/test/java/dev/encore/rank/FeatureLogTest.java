package dev.encore.rank;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import dev.encore.TestFiles;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import org.junit.jupiter.api.Test;

class FeatureLogTest {

    private static final String[] NAMES = {"retrieval_score", "track_plays"};

    /** Two requests: listener 7 with three candidates, listener 9 with one. */
    private static void write(Path path) throws IOException {
        try (FeatureLog log = FeatureLog.create(path, NAMES, 1800, 86_400, 3)) {
            log.append(0, 7, 5000, new int[] {100, 101, 102}, new float[] {2.5f, 4f, 1.25f, 0f, -0.5f, 9f});
            log.append(1, 9, 5000, new int[] {300}, new float[] {0.125f, 1f});
            assertEquals(4, log.rows());
        }
    }

    @Test
    void writesTheBytesThePythonReaderExpects() throws IOException {
        Path dir = TestFiles.tempDir();
        try {
            write(dir.resolve("features.bin"));
            // The same file sits in python/tests/data, where the Python reader is tested against it.
            assertArrayEquals(Files.readAllBytes(TestFiles.resource("feature-log-sample.bin")),
                    Files.readAllBytes(dir.resolve("features.bin")));
        } finally {
            TestFiles.delete(dir);
        }
    }

    @Test
    void rowsComeBackAsWritten() throws IOException {
        Path dir = TestFiles.tempDir();
        try {
            write(dir.resolve("features.bin"));
            FeatureLog.Rows rows = FeatureLog.read(dir.resolve("features.bin"), 100);
            assertArrayEquals(NAMES, rows.names());
            assertEquals(1800, rows.gap());
            assertEquals(86_400, rows.labelSeconds());
            assertEquals(3, rows.candidates());
            assertArrayEquals(new int[] {0, 0, 0, 1}, rows.request());
            assertArrayEquals(new int[] {7, 7, 7, 9}, rows.uid());
            assertArrayEquals(new int[] {5000, 5000, 5000, 5000}, rows.ts());
            assertArrayEquals(new int[] {100, 101, 102, 300}, rows.track());
            assertArrayEquals(new float[] {2.5f, 4f, 1.25f, 0f, -0.5f, 9f, 0.125f, 1f}, rows.features());
            assertEquals(2, FeatureLog.read(dir.resolve("features.bin"), 2).count());
        } finally {
            TestFiles.delete(dir);
        }
    }

    @Test
    void aLogWhoseWriterWasNotClosedIsRejected() throws IOException {
        Path dir = TestFiles.tempDir();
        try {
            Path path = dir.resolve("features.bin");
            write(path);
            byte[] whole = Files.readAllBytes(path);
            Files.write(path, Arrays.copyOf(whole, whole.length - 5));
            assertThrows(IOException.class, () -> FeatureLog.read(path, 100));
            Files.write(path, "not a feature log, but long enough to hold a header".getBytes());
            assertThrows(IOException.class, () -> FeatureLog.read(path, 100));
        } finally {
            TestFiles.delete(dir);
        }
    }
}
