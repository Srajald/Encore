package dev.encore.rank;

import dev.encore.features.FeatureConfig;
import dev.encore.features.FeatureStore;
import java.util.Arrays;

/**
 * The features the ranker reads for one candidate track and one listener.
 *
 * <p>This is the only code that computes them. The feature log that the ranker
 * is trained on and the request path that serves it both call {@link #fill},
 * so a feature cannot mean one thing in training and another when serving.
 * Every value comes from the feature store as of the clock, or from the
 * retrieval result, so none can include an event from the future.
 *
 * <p>Values are stored as 32-bit floats, in the log and when serving alike.
 */
public final class CandidateFeatures {

    /** Features that do not depend on the store's settings. One popularity feature per decay rate follows them. */
    private static final String[] FIXED = {
            "retrieval_score",          // dot product of the taste vector and the track vector
            "retrieval_rank",           // position in the retrieval result, 0 = best
            "retrieval_score_gap",      // best retrieval score in the result minus this one
            "listener_plays",           // all plays by the listener
            "listener_recent_plays",    // plays in the listener's recent window
            "listener_idle_seconds",    // time since the listener's latest play
            "track_plays",              // all plays of the track by anyone
            "track_recent_plays",       // times the listener played this track within their recent window
            "track_last_played_seconds", // time since the listener last played it, or -1 if not in the window
            "artist_plays",             // listener's plays of this track's artist
            "artist_share",             // the same as a share of all the listener's plays
    };

    private final String[] names;
    private final int horizons;

    public CandidateFeatures(FeatureConfig config) {
        horizons = config.decayHours().length;
        names = Arrays.copyOf(FIXED, FIXED.length + horizons);
        for (int h = 0; h < horizons; h++) {
            double hours = config.decayHours()[h];
            String label = hours == Math.rint(hours) ? Long.toString((long) hours) : Double.toString(hours);
            names[FIXED.length + h] = "track_popularity_" + label + "h";   // decayed play count of the track
        }
    }

    public int count() {
        return names.length;
    }

    public String[] names() {
        return names.clone();
    }

    /**
     * Writes one row of features per candidate into {@code out}. The caller
     * holds the lock that keeps events from being applied meanwhile.
     *
     * @param windowItems the listener's recent plays, oldest first, as {@link FeatureStore#recentPlays} returns them
     * @param windowTimes when each was played
     * @param plays       how many entries of the two arrays are in use
     * @param tracks      candidate track ids in retrieval order, best first
     * @param scores      their retrieval scores
     */
    public void fill(FeatureStore store, int uid, int[] windowItems, int[] windowTimes, int plays,
                     int[] tracks, float[] scores, float[] out) {
        long now = store.now();
        long listenerPlays = store.listenerPlays(uid);
        long idle = plays == 0 ? -1 : now - windowTimes[plays - 1];

        // The window sorted by track and then time, so each candidate's plays form one run.
        long[] played = new long[plays];
        for (int i = 0; i < plays; i++) {
            played[i] = ((long) windowItems[i] << 32) | (windowTimes[i] & 0xFFFFFFFFL);
        }
        Arrays.sort(played);

        int width = names.length;
        for (int c = 0; c < tracks.length; c++) {
            int track = tracks[c];
            int first = firstAtOrAfter(played, (long) track << 32);
            int end = firstAtOrAfter(played, ((long) track + 1) << 32);
            long lastPlayed = end > first ? now - (played[end - 1] & 0xFFFFFFFFL) : -1;
            int artistPlays = store.artistPlays(uid, track);

            int at = c * width;
            out[at] = scores[c];
            out[at + 1] = c;
            out[at + 2] = scores[0] - scores[c];
            out[at + 3] = listenerPlays;
            out[at + 4] = plays;
            out[at + 5] = idle;
            out[at + 6] = store.trackPlays(track);
            out[at + 7] = end - first;
            out[at + 8] = lastPlayed;
            out[at + 9] = artistPlays;
            out[at + 10] = listenerPlays == 0 ? 0 : (float) ((double) artistPlays / listenerPlays);
            for (int h = 0; h < horizons; h++) {
                out[at + FIXED.length + h] = (float) store.trackPopularity(track, h);
            }
        }
    }

    private static int firstAtOrAfter(long[] sorted, long key) {
        int low = 0;
        int high = sorted.length;
        while (low < high) {
            int mid = (low + high) >>> 1;
            if (sorted[mid] < key) {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        return low;
    }
}
