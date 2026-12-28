package dev.encore.event;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import dev.encore.TestFiles;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;

class EventFileTest {

    /** events-sample.bin was written by the Python event-file writer with exactly these five events. */
    @Test
    void readsAFileWrittenByThePythonSide() throws IOException {
        EventFile file = EventFile.open(TestFiles.resource("events-sample.bin"));
        assertEquals(5, file.count());
        assertEquals(new Event(5, 1, 100, 180, 100, Event.LISTEN, true), file.get(0));
        assertEquals(new Event(5, 2, 200, 240, 30, Event.LISTEN, false), file.get(1));
        assertEquals(new Event(10, 1, 100, 0, 0, Event.LIKE, true), file.get(2));
        assertEquals(new Event(15, 3, 300, 65535, 50, Event.LISTEN, false), file.get(3));
        assertEquals(new Event(25_999_995, 70_000, 934_056, 0, 0, Event.UNDISLIKE, false), file.get(4));
        assertTrue(file.get(0).isPositiveListen());
        assertTrue(!file.get(1).isPositiveListen() && !file.get(2).isPositiveListen());
        assertTrue(file.get(3).isPositiveListen());
    }

    @Test
    void anEventSurvivesEncodingAndDecoding() {
        Event event = new Event(123_456, 42, 934_000, 65_535, 100, Event.DISLIKE, true);
        ByteBuffer bytes = ByteBuffer.allocate(Event.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        event.write(bytes);
        assertEquals(Event.BYTES, bytes.position());
        assertEquals(event, Event.read(bytes, 0));
    }

    @Test
    void rejectsAFileOfTheWrongLength() throws IOException {
        Path copy = Files.createTempFile("encore-events", ".bin");
        try {
            byte[] bytes = Files.readAllBytes(TestFiles.resource("events-sample.bin"));
            Files.write(copy, java.util.Arrays.copyOf(bytes, bytes.length - 3));
            assertThrows(IOException.class, () -> EventFile.open(copy));
        } finally {
            Files.deleteIfExists(copy);
        }
    }
}
