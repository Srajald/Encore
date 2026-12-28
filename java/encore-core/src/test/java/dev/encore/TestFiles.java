package dev.encore;

import dev.encore.event.Event;
import java.io.IOException;
import java.net.URISyntaxException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Comparator;
import java.util.stream.Stream;

/** Temporary directories and bundled sample files for tests. */
public final class TestFiles {

    private TestFiles() {
    }

    public static Path tempDir() throws IOException {
        return Files.createTempDirectory("encore-test");
    }

    public static void delete(Path dir) throws IOException {
        try (Stream<Path> files = Files.walk(dir)) {
            for (Path path : files.sorted(Comparator.reverseOrder()).toList()) {
                Files.delete(path);
            }
        }
    }

    /** Writes an event file in the layout the Python converter produces (docs/event-file.md). */
    public static void writeEvents(Path path, Event... events) throws IOException {
        ByteBuffer file = ByteBuffer.allocate(32 + Event.BYTES * events.length).order(ByteOrder.LITTLE_ENDIAN);
        file.put("ENCEVT01".getBytes(StandardCharsets.US_ASCII)).putInt(Event.BYTES).putLong(events.length);
        file.putInt(events.length == 0 ? 0 : events[0].ts());
        file.putInt(events.length == 0 ? 0 : events[events.length - 1].ts());
        file.putInt(0);
        for (Event event : events) {
            event.write(file);
        }
        Files.write(path, file.array());
    }

    /** A file from src/test/resources. */
    public static Path resource(String name) {
        try {
            return Path.of(TestFiles.class.getResource("/" + name).toURI());
        } catch (URISyntaxException e) {
            throw new IllegalStateException(e);
        }
    }
}
