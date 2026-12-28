package dev.encore.event;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;

/**
 * Read-only view of the time-sorted event file written by the Python converter
 * (docs/event-file.md). The file is memory-mapped, so it must be under 2 GB,
 * which is about 134 million events.
 */
public final class EventFile {

    private static final byte[] MAGIC = "ENCEVT01".getBytes(StandardCharsets.US_ASCII);
    private static final int HEADER_BYTES = 32;

    private final ByteBuffer file;
    private final int count;

    private EventFile(ByteBuffer file, int count) {
        this.file = file;
        this.count = count;
    }

    public static EventFile open(Path path) throws IOException {
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.READ)) {
            if (channel.size() < HEADER_BYTES || channel.size() > Integer.MAX_VALUE) {
                throw new IOException(path + " is not an event file this reader can map");
            }
            ByteBuffer file = channel.map(FileChannel.MapMode.READ_ONLY, 0, channel.size())
                    .order(ByteOrder.LITTLE_ENDIAN);
            byte[] magic = new byte[MAGIC.length];
            file.get(0, magic);
            long count = file.getLong(12);
            if (!Arrays.equals(magic, MAGIC) || file.getInt(8) != Event.BYTES
                    || HEADER_BYTES + count * Event.BYTES != channel.size()) {
                throw new IOException(path + " is not an Encore event file");
            }
            return new EventFile(file, (int) count);
        }
    }

    public int count() {
        return count;
    }

    /** The timestamp of one event, without building the event. */
    public int ts(int index) {
        return file.getInt(HEADER_BYTES + index * Event.BYTES);
    }

    public Event get(int index) {
        return Event.read(file, HEADER_BYTES + index * Event.BYTES);
    }
}
