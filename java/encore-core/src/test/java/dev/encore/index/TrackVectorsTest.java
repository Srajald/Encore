package dev.encore.index;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;

class TrackVectorsTest {

    @Test
    void readsTheLayoutThePythonExporterWrites() throws IOException {
        // Two tracks (ids 5 and 70000) with three values each, exactly as docs/model-files.md lays them out.
        byte[] file = {
            'E', 'N', 'C', 'V', 'E', 'C', '0', '1',
            2, 0, 0, 0,
            3, 0, 0, 0,
            5, 0, 0, 0,
            0x70, 0x11, 0x01, 0,
            0, 0, (byte) 0x80, 0x3f,   0, 0, 0, 0x40,   0, 0, 0x40, 0x40,
            0, 0, 0, (byte) 0xbf,      0, 0, 0, 0,      0, 0, (byte) 0x80, 0x40,
        };
        Path path = Files.createTempFile("encore-vectors", ".bin");
        try {
            Files.write(path, file);
            TrackVectors tracks = TrackVectors.load(path);
            assertEquals(3, tracks.dim());
            assertArrayEquals(new int[] {5, 70000}, tracks.ids());
            assertArrayEquals(new float[] {1f, 2f, 3f, -0.5f, 0f, 4f}, tracks.data());

            tracks.write(path);
            assertArrayEquals(file, Files.readAllBytes(path));
        } finally {
            Files.deleteIfExists(path);
        }
    }

    @Test
    void rejectsOtherFiles() throws IOException {
        Path path = Files.createTempFile("encore-vectors", ".bin");
        try {
            Files.write(path, new byte[32]);
            assertThrows(IOException.class, () -> TrackVectors.load(path));
        } finally {
            Files.deleteIfExists(path);
        }
    }
}
