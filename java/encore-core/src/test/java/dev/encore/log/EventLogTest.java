package dev.encore.log;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import dev.encore.TestFiles;
import dev.encore.event.Event;
import java.io.IOException;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;

class EventLogTest {

    /** Room for the 16-byte header and exactly ten records per segment. */
    private static final long SMALL_SEGMENT = 16 + 10 * EventLog.RECORD_BYTES;

    private static Event event(int n) {
        return new Event(n, n % 7, 1000 + n, n % 300, n % 101, n % 5, n % 2 == 0);
    }

    private static List<Event> read(EventLog log, long from) throws IOException {
        List<Event> events = new ArrayList<>();
        log.replay(from, events::add);
        return events;
    }

    private static List<Path> segments(Path dir) throws IOException {
        try (Stream<Path> files = Files.list(dir)) {
            return files.sorted().toList();
        }
    }

    @Test
    void recordsComeBackInOrderAcrossSegmentsAndReopens() throws IOException {
        Path dir = TestFiles.tempDir();
        try {
            try (EventLog log = EventLog.open(dir, SMALL_SEGMENT)) {
                for (int n = 0; n < 25; n++) {
                    assertEquals(n, log.append(event(n)));
                }
                assertEquals(5, read(log, 20).size());   // records still in the write buffer are visible
            }
            assertEquals(3, segments(dir).size());
            try (EventLog log = EventLog.open(dir, SMALL_SEGMENT)) {
                assertEquals(25, log.size());
                assertEquals(25, log.append(event(25)));
                List<Event> all = read(log, 0);
                assertEquals(26, all.size());
                for (int n = 0; n < all.size(); n++) {
                    assertEquals(event(n), all.get(n));
                }
                assertEquals(event(17), read(log, 17).get(0));
            }
        } finally {
            TestFiles.delete(dir);
        }
    }

    @Test
    void aHalfWrittenFinalRecordIsCutOff() throws IOException {
        Path dir = TestFiles.tempDir();
        try {
            try (EventLog log = EventLog.open(dir, SMALL_SEGMENT)) {
                for (int n = 0; n < 14; n++) {
                    log.append(event(n));
                }
            }
            Path last = segments(dir).get(1);
            try (FileChannel channel = FileChannel.open(last, StandardOpenOption.WRITE)) {
                channel.truncate(channel.size() - 7);   // a crash in the middle of record 13
            }
            try (EventLog log = EventLog.open(dir, SMALL_SEGMENT)) {
                assertEquals(13, log.size());
                assertEquals(13, log.append(event(99)));
                List<Event> all = read(log, 0);
                assertEquals(event(12), all.get(12));
                assertEquals(event(99), all.get(13));
            }
        } finally {
            TestFiles.delete(dir);
        }
    }

    @Test
    void aFinalRecordWithABadChecksumIsCutOff() throws IOException {
        Path dir = TestFiles.tempDir();
        try {
            try (EventLog log = EventLog.open(dir, SMALL_SEGMENT)) {
                for (int n = 0; n < 14; n++) {
                    log.append(event(n));
                }
            }
            flipLastByte(segments(dir).get(1));
            try (EventLog log = EventLog.open(dir, SMALL_SEGMENT)) {
                assertEquals(13, log.size());
            }
        } finally {
            TestFiles.delete(dir);
        }
    }

    @Test
    void damageInAnEarlierSegmentIsReportedNotHidden() throws IOException {
        Path dir = TestFiles.tempDir();
        try {
            try (EventLog log = EventLog.open(dir, SMALL_SEGMENT)) {
                for (int n = 0; n < 14; n++) {
                    log.append(event(n));
                }
            }
            flipLastByte(segments(dir).get(0));
            try (EventLog log = EventLog.open(dir, SMALL_SEGMENT)) {
                assertEquals(14, log.size());
                IOException error = assertThrows(IOException.class, () -> read(log, 0));
                assertTrue(error.getMessage().contains("record 9"));
            }
        } finally {
            TestFiles.delete(dir);
        }
    }

    private static void flipLastByte(Path file) throws IOException {
        byte[] bytes = Files.readAllBytes(file);
        bytes[bytes.length - 1] ^= 0x55;
        Files.write(file, bytes);
    }
}
