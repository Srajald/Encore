package dev.encore.features;

import static org.junit.jupiter.api.Assertions.assertEquals;

import dev.encore.TestFiles;
import java.io.IOException;
import org.junit.jupiter.api.Test;

class ArtistMapTest {

    /** track-artists-sample.bin was written by the Python exporter: tracks 100, 200, 300 by artists 7, 8, 9. */
    @Test
    void readsAFileWrittenByThePythonSide() throws IOException {
        ArtistMap map = ArtistMap.load(TestFiles.resource("track-artists-sample.bin"));
        assertEquals(7, map.artistOf(100));
        assertEquals(8, map.artistOf(200));
        assertEquals(9, map.artistOf(300));
        assertEquals(ArtistMap.UNKNOWN, map.artistOf(150));
    }
}
