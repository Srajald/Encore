package dev.encore.rank;

import java.io.Closeable;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;

/**
 * The ranker's training data, written by the serving code as it answers
 * requests: one fixed-size row per candidate, holding the request, the
 * listener, the time, the candidate track and the features exactly as the
 * ranker would have seen them. Rows of one request are consecutive and in
 * retrieval order. Labels are not here; the trainer joins them afterwards
 * from the events that followed each request. Format: docs/feature-log.md.
 */
public final class FeatureLog implements Closeable {

    private static final byte[] MAGIC = "ENCFLG01".getBytes(StandardCharsets.US_ASCII);
    private static final int FIXED_HEADER_BYTES = 40;
    private static final int ROWS_OFFSET = 16;
    private static final int ROW_PREFIX_BYTES = 4 * Integer.BYTES;

    private final FileChannel channel;
    private final ByteBuffer buffer = ByteBuffer.allocateDirect(1 << 20).order(ByteOrder.LITTLE_ENDIAN);
    private final int features;
    private long rows;

    private FeatureLog(FileChannel channel, int features) {
        this.channel = channel;
        this.features = features;
    }

    /**
     * Starts a new log, replacing any file already at the path.
     *
     * @param gap          seconds between the newest event a request could see and the request itself
     * @param labelSeconds how long after a request a play still counts as that request's label
     * @param candidates   the most candidates any request has
     */
    public static FeatureLog create(Path path, String[] names, int gap, int labelSeconds, int candidates)
            throws IOException {
        ByteBuffer header = ByteBuffer.allocate(headerBytes(names)).order(ByteOrder.LITTLE_ENDIAN);
        header.put(MAGIC).putInt(header.capacity()).putInt(names.length).putLong(0)
                .putInt(gap).putInt(labelSeconds).putInt(candidates).putInt(0);
        for (String name : names) {
            byte[] bytes = name.getBytes(StandardCharsets.UTF_8);
            header.putShort((short) bytes.length).put(bytes);
        }
        header.flip();
        FileChannel channel = FileChannel.open(path, StandardOpenOption.CREATE, StandardOpenOption.WRITE,
                StandardOpenOption.TRUNCATE_EXISTING);
        while (header.hasRemaining()) {
            channel.write(header);
        }
        return new FeatureLog(channel, names.length);
    }

    private static int headerBytes(String[] names) {
        int bytes = FIXED_HEADER_BYTES;
        for (String name : names) {
            bytes += Short.BYTES + name.getBytes(StandardCharsets.UTF_8).length;
        }
        return bytes;
    }

    /**
     * Appends one request: a row per candidate.
     *
     * @param features one row of features per track, rows laid end to end
     */
    public void append(int request, int uid, int ts, int[] tracks, float[] features) throws IOException {
        int rowBytes = ROW_PREFIX_BYTES + this.features * Float.BYTES;
        for (int c = 0; c < tracks.length; c++) {
            if (buffer.remaining() < rowBytes) {
                drain();
            }
            buffer.putInt(request).putInt(uid).putInt(ts).putInt(tracks[c]);
            for (int f = 0; f < this.features; f++) {
                buffer.putFloat(features[c * this.features + f]);
            }
        }
        rows += tracks.length;
    }

    public long rows() {
        return rows;
    }

    private void drain() throws IOException {
        buffer.flip();
        while (buffer.hasRemaining()) {
            channel.write(buffer);
        }
        buffer.clear();
    }

    /** Writes what is buffered and records the row count in the header, which marks the log as complete. */
    @Override
    public void close() throws IOException {
        try (channel) {
            drain();
            ByteBuffer count = ByteBuffer.allocate(Long.BYTES).order(ByteOrder.LITTLE_ENDIAN).putLong(0, rows);
            channel.write(count, ROWS_OFFSET);
            channel.force(true);
        }
    }

    /** Rows read back from a log. Feature rows are laid end to end, as in {@link #append}. */
    public record Rows(String[] names, int gap, int labelSeconds, int candidates, int[] request, int[] uid,
                       int[] ts, int[] track, float[] features) {

        public int count() {
            return request.length;
        }
    }

    /** Reads up to {@code limit} rows from the start of a completed log. */
    public static Rows read(Path path, int limit) throws IOException {
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.READ)) {
            ByteBuffer fixed = ByteBuffer.allocate(FIXED_HEADER_BYTES).order(ByteOrder.LITTLE_ENDIAN);
            readFully(channel, fixed, 0, path);
            byte[] magic = new byte[MAGIC.length];
            fixed.get(magic);
            if (!Arrays.equals(magic, MAGIC)) {
                throw new IOException(path + " is not an Encore feature log");
            }
            int headerBytes = fixed.getInt();
            int featureCount = fixed.getInt();
            long rows = fixed.getLong();
            int gap = fixed.getInt();
            int labelSeconds = fixed.getInt();
            int candidates = fixed.getInt();
            int rowBytes = ROW_PREFIX_BYTES + featureCount * Float.BYTES;
            if (headerBytes < FIXED_HEADER_BYTES || featureCount < 0
                    || channel.size() != headerBytes + rows * rowBytes) {
                throw new IOException(path + " is incomplete: its writer was not closed");
            }

            ByteBuffer nameBytes = ByteBuffer.allocate(headerBytes - FIXED_HEADER_BYTES)
                    .order(ByteOrder.LITTLE_ENDIAN);
            readFully(channel, nameBytes, FIXED_HEADER_BYTES, path);
            String[] names = new String[featureCount];
            for (int f = 0; f < featureCount; f++) {
                byte[] name = new byte[nameBytes.getShort() & 0xFFFF];
                nameBytes.get(name);
                names[f] = new String(name, StandardCharsets.UTF_8);
            }

            int count = (int) Math.min(rows, limit);
            ByteBuffer body = ByteBuffer.allocate(Math.multiplyExact(count, rowBytes)).order(ByteOrder.LITTLE_ENDIAN);
            readFully(channel, body, headerBytes, path);
            int[] request = new int[count];
            int[] uid = new int[count];
            int[] ts = new int[count];
            int[] track = new int[count];
            float[] features = new float[count * featureCount];
            for (int row = 0; row < count; row++) {
                request[row] = body.getInt();
                uid[row] = body.getInt();
                ts[row] = body.getInt();
                track[row] = body.getInt();
                for (int f = 0; f < featureCount; f++) {
                    features[row * featureCount + f] = body.getFloat();
                }
            }
            return new Rows(names, gap, labelSeconds, candidates, request, uid, ts, track, features);
        }
    }

    private static void readFully(FileChannel channel, ByteBuffer into, long position, Path path)
            throws IOException {
        while (into.hasRemaining()) {
            int n = channel.read(into, position + into.position());
            if (n < 0) {
                throw new IOException(path + " is shorter than its header says");
            }
        }
        into.flip();
    }
}
