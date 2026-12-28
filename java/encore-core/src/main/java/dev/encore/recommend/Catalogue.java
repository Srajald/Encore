package dev.encore.recommend;

import dev.encore.index.TrackVectors;
import java.util.Arrays;

/**
 * The tracks the model knows, in the row order shared by the track vectors,
 * the index and the encoder's inputs.
 */
public final class Catalogue {

    private final int[] trackIds;

    private Catalogue(int[] trackIds) {
        this.trackIds = trackIds;
    }

    public static Catalogue of(TrackVectors tracks) {
        int[] ids = tracks.ids();
        for (int row = 1; row < ids.length; row++) {
            if (ids[row - 1] >= ids[row]) {
                throw new IllegalArgumentException("track ids must be ascending");
            }
        }
        return new Catalogue(ids);
    }

    public int size() {
        return trackIds.length;
    }

    public int trackId(int row) {
        return trackIds[row];
    }

    /** The track's row, or -1 for a track the model has never seen. */
    public int rowOf(int trackId) {
        int row = Arrays.binarySearch(trackIds, trackId);
        return row >= 0 ? row : -1;
    }
}
