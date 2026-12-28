package dev.encore.index;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;

/**
 * Vectors with their ids, as exported by the Python side (docs/model-files.md).
 * Row r occupies data[r * dim] to data[(r + 1) * dim - 1].
 */
public record TrackVectors(int[] ids, float[] data, int dim) {

    private static final byte[] MAGIC = "ENCVEC01".getBytes(StandardCharsets.US_ASCII);
    private static final int HEADER_BYTES = 16;

    public int count() {
        return ids.length;
    }

    public float[] vector(int row) {
        return Arrays.copyOfRange(data, row * dim, (row + 1) * dim);
    }

    public static TrackVectors load(Path path) throws IOException {
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.READ)) {
            ByteBuffer file = channel.map(FileChannel.MapMode.READ_ONLY, 0, channel.size())
                    .order(ByteOrder.LITTLE_ENDIAN);
            byte[] magic = new byte[MAGIC.length];
            file.get(magic);
            if (!Arrays.equals(magic, MAGIC)) {
                throw new IOException(path + " is not an Encore vector file");
            }
            int count = file.getInt();
            int dim = file.getInt();
            int[] ids = new int[count];
            file.asIntBuffer().get(ids);
            file.position(HEADER_BYTES + 4 * count);
            float[] data = new float[count * dim];
            file.asFloatBuffer().get(data);
            return new TrackVectors(ids, data, dim);
        }
    }

    public void write(Path path) throws IOException {
        ByteBuffer file = ByteBuffer.allocate(HEADER_BYTES + 4 * ids.length + 4 * data.length)
                .order(ByteOrder.LITTLE_ENDIAN);
        file.put(MAGIC).putInt(ids.length).putInt(dim);
        file.asIntBuffer().put(ids);
        file.position(HEADER_BYTES + 4 * ids.length);
        file.asFloatBuffer().put(data);
        file.position(0);
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.CREATE,
                StandardOpenOption.WRITE, StandardOpenOption.TRUNCATE_EXISTING)) {
            while (file.hasRemaining()) {
                channel.write(file);
            }
        }
    }
}
