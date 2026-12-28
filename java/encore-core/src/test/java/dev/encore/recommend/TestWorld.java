package dev.encore.recommend;

import dev.encore.features.ArtistMap;
import dev.encore.features.DurableStore;
import dev.encore.features.FeatureConfig;
import dev.encore.index.Dot;
import dev.encore.index.TrackVectors;
import dev.encore.log.EventLog;
import dev.encore.rank.CandidateFeatures;
import dev.encore.rank.Ranker;
import dev.encore.time.Clock;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;

/**
 * A world small enough to reason about by hand: thirty tracks with ids 100 to
 * 129, and a stand-in model under which a track scores the sum of the positions
 * (1 = oldest in the window) at which the listener played it. The most recent
 * plays therefore come first, and unplayed tracks follow in id order.
 */
public final class TestWorld {

    public static final int TRACKS = 30;
    public static final int FIRST_TRACK = 100;
    public static final int WINDOW = 3;
    public static final FeatureConfig CONFIG = new FeatureConfig(8, 24);

    private TestWorld() {
    }

    public static TrackVectors tracks() {
        int[] ids = new int[TRACKS];
        float[] data = new float[TRACKS * TRACKS];
        for (int row = 0; row < TRACKS; row++) {
            ids[row] = FIRST_TRACK + row;
            data[row * TRACKS + row] = 1;
        }
        return new TrackVectors(ids, data, TRACKS);
    }

    public static TasteEncoder encoder() {
        return new TasteEncoder() {
            @Override
            public int length() {
                return WINDOW;
            }

            @Override
            public float[] encode(long[] history) {
                float[] taste = new float[TRACKS];
                for (int i = 0; i < history.length; i++) {
                    if (history[i] > 0) {
                        taste[(int) history[i] - 1] += i + 1;
                    }
                }
                return taste;
            }
        };
    }

    public static Engine engine(Path dir, Clock clock, int skipRecent) throws IOException {
        return engine(dir, clock, skipRecent, null, 0);
    }

    /** The same world with a second stage: the ranker re-orders the best `candidates` tracks. */
    public static Engine engine(Path dir, Clock clock, int skipRecent, Ranker ranker, int candidates)
            throws IOException {
        TrackVectors tracks = tracks();
        DurableStore store = DurableStore.open(dir, clock, CONFIG, ArtistMap.none(), EventLog.DEFAULT_SEGMENT_BYTES);
        return new Engine(store, Catalogue.of(tracks), encoder(), Retriever.exact(tracks, Dot.SCALAR), skipRecent,
                ranker, candidates);
    }

    /** Position of a named feature in each candidate's row. */
    public static int feature(String name) {
        return Arrays.asList(new CandidateFeatures(CONFIG).names()).indexOf(name);
    }

    /** A stand-in ranker whose score is one of the features. */
    public static Ranker rankBy(String name) {
        int width = new CandidateFeatures(CONFIG).count();
        int at = feature(name);
        return new Ranker() {
            @Override
            public int features() {
                return width;
            }

            @Override
            public void score(float[] features, int rows, double[] scores) {
                for (int row = 0; row < rows; row++) {
                    scores[row] = features[row * width + at];
                }
            }
        };
    }
}
