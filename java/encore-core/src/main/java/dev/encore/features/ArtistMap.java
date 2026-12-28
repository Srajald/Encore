package dev.encore.features;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

/** Which artist a track belongs to, loaded from the file the Python side writes (docs/event-file.md). */
public final class ArtistMap {

    public static final int UNKNOWN = -1;

    private static final byte[] MAGIC = "ENCMAP01".getBytes(StandardCharsets.US_ASCII);
    private static final int HEADER_BYTES = 16;

    private final int[] tracks;    // ascending
    private final int[] artists;   // artist of tracks[i]

    private ArtistMap(int[] tracks, int[] artists) {
        this.tracks = tracks;
        this.artists = artists;
    }

    /** Tracks must be in ascending order. */
    public static ArtistMap of(int[] tracks, int[] artists) {
        return new ArtistMap(tracks.clone(), artists.clone());
    }

    public static ArtistMap none() {
        return new ArtistMap(new int[0], new int[0]);
    }

    public static ArtistMap load(Path path) throws IOException {
        ByteBuffer file = ByteBuffer.wrap(Files.readAllBytes(path)).order(ByteOrder.LITTLE_ENDIAN);
        byte[] magic = new byte[MAGIC.length];
        file.get(magic);
        if (!Arrays.equals(magic, MAGIC)) {
            throw new IOException(path + " is not an Encore track-artist file");
        }
        int count = file.getInt();
        int[] tracks = new int[count];
        int[] artists = new int[count];
        file.position(HEADER_BYTES).asIntBuffer().get(tracks).get(artists);
        return new ArtistMap(tracks, artists);
    }

    public int artistOf(int track) {
        int at = Arrays.binarySearch(tracks, track);
        return at >= 0 ? artists[at] : UNKNOWN;
    }
}
