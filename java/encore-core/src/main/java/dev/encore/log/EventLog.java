package dev.encore.log;

import dev.encore.event.Event;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.function.Consumer;
import java.util.stream.Stream;
import java.util.zip.CRC32C;

/**
 * Append-only log of events, the durable record the feature store is rebuilt from.
 *
 * <p>Records are numbered from 0. Each is the 16-byte event followed by a
 * CRC32C of those bytes. They are stored in segment files named after the
 * number of their first record; a segment starts with an 8-byte magic and that
 * number, and a new one is started when the current one is full.
 *
 * <p>A crash can leave the last record half written. Opening the log finds the
 * first record of the last segment that is incomplete or fails its checksum and
 * cuts the file there. A bad record anywhere else is corruption and is reported.
 *
 * <p>Appends are buffered: {@link #flush} hands them to the operating system and
 * {@link #sync} forces them to disk. One thread appends at a time.
 */
public final class EventLog implements AutoCloseable {

    public static final int RECORD_BYTES = Event.BYTES + Integer.BYTES;
    public static final long DEFAULT_SEGMENT_BYTES = 64L << 20;

    private static final byte[] MAGIC = "ENCLOG01".getBytes(StandardCharsets.US_ASCII);
    private static final int HEADER_BYTES = MAGIC.length + Long.BYTES;
    private static final String SUFFIX = ".seg";

    private final Path dir;
    private final long recordsPerSegment;
    private final List<Long> segmentStarts = new ArrayList<>();
    private final ByteBuffer buffer = ByteBuffer.allocate(RECORD_BYTES * 4096).order(ByteOrder.LITTLE_ENDIAN);
    private final CRC32C crc = new CRC32C();
    private FileChannel tail;
    private long size;

    private EventLog(Path dir, long segmentBytes) {
        this.dir = dir;
        this.recordsPerSegment = Math.max(1, (segmentBytes - HEADER_BYTES) / RECORD_BYTES);
    }

    /** Opens the log in a directory, creating it if needed and repairing a torn final record. */
    public static EventLog open(Path dir, long segmentBytes) throws IOException {
        Files.createDirectories(dir);
        EventLog log = new EventLog(dir, segmentBytes);
        try (Stream<Path> files = Files.list(dir)) {
            files.map(p -> p.getFileName().toString()).filter(n -> n.endsWith(SUFFIX)).sorted()
                    .forEach(n -> log.segmentStarts.add(Long.parseLong(n.substring(0, n.length() - SUFFIX.length()))));
        }
        if (log.segmentStarts.isEmpty()) {
            log.startSegment(0);
            return log;
        }
        for (int i = 0; i + 1 < log.segmentStarts.size(); i++) {
            long start = log.segmentStarts.get(i);
            long records = log.segmentStarts.get(i + 1) - start;
            if (Files.size(log.path(start)) != HEADER_BYTES + records * RECORD_BYTES) {
                throw new IOException("segment " + log.path(start) + " has the wrong length");
            }
        }
        long last = log.segmentStarts.get(log.segmentStarts.size() - 1);
        long valid = log.countValidRecords(log.path(last));
        log.tail = FileChannel.open(log.path(last), StandardOpenOption.WRITE);
        if (log.tail.size() < HEADER_BYTES) {
            log.writeHeader(last);
        }
        log.tail.truncate(HEADER_BYTES + valid * RECORD_BYTES);
        log.tail.position(log.tail.size());
        log.size = last + valid;
        return log;
    }

    /** Number of records, which is also the number the next record will get. */
    public long size() {
        return size;
    }

    public long append(Event event) throws IOException {
        if (size - segmentStarts.get(segmentStarts.size() - 1) == recordsPerSegment) {
            sync();
            tail.close();
            startSegment(size);
        }
        if (buffer.remaining() < RECORD_BYTES) {
            flush();
        }
        int at = buffer.position();
        event.write(buffer);
        buffer.putInt(checksum(buffer.array(), at));
        return size++;
    }

    public void flush() throws IOException {
        buffer.flip();
        while (buffer.hasRemaining()) {
            tail.write(buffer);
        }
        buffer.clear();
    }

    public void sync() throws IOException {
        flush();
        tail.force(false);
    }

    /** Feeds records from..size-1 to the consumer in order, verifying every checksum. */
    public void replay(long from, Consumer<Event> consumer) throws IOException {
        flush();
        ByteBuffer chunk = ByteBuffer.allocate(RECORD_BYTES * 4096).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < segmentStarts.size(); i++) {
            long start = segmentStarts.get(i);
            long end = i + 1 < segmentStarts.size() ? segmentStarts.get(i + 1) : size;
            if (end <= from) {
                continue;
            }
            long sequence = Math.max(start, from);
            try (FileChannel channel = FileChannel.open(path(start), StandardOpenOption.READ)) {
                channel.position(HEADER_BYTES + (sequence - start) * RECORD_BYTES);
                while (sequence < end) {
                    chunk.clear();
                    chunk.limit((int) Math.min(chunk.capacity(), (end - sequence) * RECORD_BYTES));
                    while (chunk.hasRemaining() && channel.read(chunk) >= 0) {
                        // keep reading until the chunk is full
                    }
                    for (int at = 0; at + RECORD_BYTES <= chunk.position(); at += RECORD_BYTES, sequence++) {
                        if (chunk.getInt(at + Event.BYTES) != checksum(chunk.array(), at)) {
                            throw new IOException("record " + sequence + " in " + path(start) + " is corrupt");
                        }
                        consumer.accept(Event.read(chunk, at));
                    }
                    if (chunk.position() < chunk.limit()) {
                        throw new IOException(path(start) + " ends before record " + sequence);
                    }
                }
            }
        }
    }

    @Override
    public void close() throws IOException {
        sync();
        tail.close();
    }

    private Path path(long start) {
        return dir.resolve(String.format("%020d%s", start, SUFFIX));
    }

    private void startSegment(long start) throws IOException {
        tail = FileChannel.open(path(start), StandardOpenOption.CREATE, StandardOpenOption.WRITE,
                StandardOpenOption.TRUNCATE_EXISTING);
        writeHeader(start);
        segmentStarts.add(start);
    }

    private void writeHeader(long start) throws IOException {
        ByteBuffer header = ByteBuffer.allocate(HEADER_BYTES).order(ByteOrder.LITTLE_ENDIAN);
        header.put(MAGIC).putLong(start).flip();
        tail.position(0);
        while (header.hasRemaining()) {
            tail.write(header);
        }
    }

    private int checksum(byte[] bytes, int offset) {
        crc.reset();
        crc.update(bytes, offset, Event.BYTES);
        return (int) crc.getValue();
    }

    /** Counts the complete, checksum-valid records at the start of a segment. */
    private long countValidRecords(Path segment) throws IOException {
        long valid = 0;
        try (FileChannel channel = FileChannel.open(segment, StandardOpenOption.READ)) {
            channel.position(HEADER_BYTES);
            ByteBuffer chunk = ByteBuffer.allocate(RECORD_BYTES * 4096).order(ByteOrder.LITTLE_ENDIAN);
            while (true) {
                chunk.clear();
                while (chunk.hasRemaining() && channel.read(chunk) >= 0) {
                    // keep reading until the chunk is full or the file ends
                }
                int complete = chunk.position() / RECORD_BYTES;
                for (int r = 0; r < complete; r++) {
                    if (chunk.getInt(r * RECORD_BYTES + Event.BYTES) != checksum(chunk.array(), r * RECORD_BYTES)) {
                        return valid;
                    }
                    valid++;
                }
                if (chunk.hasRemaining()) {
                    return valid;
                }
            }
        }
    }
}
