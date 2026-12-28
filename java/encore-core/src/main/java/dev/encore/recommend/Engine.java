package dev.encore.recommend;

import dev.encore.event.Event;
import dev.encore.features.DurableStore;
import dev.encore.features.FeatureStore;
import dev.encore.index.Hits;
import dev.encore.rank.CandidateFeatures;
import dev.encore.rank.Ranker;
import java.io.IOException;
import java.util.concurrent.locks.ReadWriteLock;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import java.util.function.IntPredicate;

/**
 * The serving path: events in, recommendations out.
 *
 * <p>A recommendation reads the listener's recent plays from the feature
 * store, encodes them into a taste vector, and asks the retriever for the
 * tracks that score highest against it. With a ranker, the retriever returns
 * a wider set of candidates, the engine computes features for each, and the
 * ranker's scores decide the final order.
 *
 * <p>Threading: any number of threads may call {@link #recommend}; events are
 * applied one at a time. A request holds the read lock twice and briefly:
 * while it copies the listener's history, and while it reads the candidates'
 * features. The model and the index never block an event. An event can land
 * between the two, so features may be a moment newer than the history; both
 * are still values that were true during the request.
 */
public final class Engine implements AutoCloseable {

    private final ReadWriteLock lock = new ReentrantReadWriteLock();
    private final DurableStore store;
    private final Catalogue catalogue;
    private final TasteEncoder encoder;
    private final Retriever retriever;
    private final int skipRecent;
    private final CandidateFeatures featureSet;
    private final Ranker ranker;
    private final int candidates;

    /**
     * Retrieval only.
     *
     * @param skipRecent how many of the listener's latest plays must not be
     *                   recommended back to them; 0 recommends freely
     */
    public Engine(DurableStore store, Catalogue catalogue, TasteEncoder encoder, Retriever retriever,
                  int skipRecent) {
        this(store, catalogue, encoder, retriever, skipRecent, null, 0);
    }

    /**
     * Retrieval followed by a ranker.
     *
     * @param ranker     scores the candidates; null leaves retrieval order as the answer
     * @param candidates how many tracks retrieval hands to the ranker
     */
    public Engine(DurableStore store, Catalogue catalogue, TasteEncoder encoder, Retriever retriever,
                  int skipRecent, Ranker ranker, int candidates) {
        this.store = store;
        this.catalogue = catalogue;
        this.encoder = encoder;
        this.retriever = retriever;
        this.skipRecent = skipRecent;
        this.featureSet = new CandidateFeatures(store.features().config());
        this.ranker = ranker;
        this.candidates = candidates;
        if (ranker != null && ranker.features() != featureSet.count()) {
            throw new IllegalArgumentException("the ranker reads " + ranker.features()
                    + " features but the engine computes " + featureSet.count());
        }
    }

    /** Names of the features computed for each candidate, in row order. */
    public String[] featureNames() {
        return featureSet.names();
    }

    public boolean ranked() {
        return ranker != null;
    }

    /** Logs and applies one event. Returns its number in the log. */
    public long accept(Event event) throws IOException {
        lock.writeLock().lock();
        try {
            return store.accept(event);
        } finally {
            lock.writeLock().unlock();
        }
    }

    public void checkpoint() throws IOException {
        lock.writeLock().lock();
        try {
            store.checkpoint();
        } finally {
            lock.writeLock().unlock();
        }
    }

    /** Number of events applied so far. */
    public long applied() {
        lock.readLock().lock();
        try {
            return store.features().applied();
        } finally {
            lock.readLock().unlock();
        }
    }

    /** Up to k tracks for the listener, best first. Empty for a listener with no usable history. */
    public Recommendation recommend(int uid, int k) {
        // A Flight Recorder event per request. Unless a recording has enabled it, the clock is never read.
        RecommendEvent event = new RecommendEvent();
        boolean timed = event.isEnabled();
        event.begin();
        long t0 = timed ? System.nanoTime() : 0;

        History history = history(uid);
        long t1 = timed ? System.nanoTime() : 0;
        if (history == null) {
            event.historyNanos = t1 - t0;
            event.commit();
            return Recommendation.EMPTY;
        }
        float[] taste = encoder.encode(history.window());
        long t2 = timed ? System.nanoTime() : 0;
        Hits hits = search(history, taste, ranker == null ? k : Math.max(candidates, k));
        long t3 = timed ? System.nanoTime() : 0;

        Recommendation result;
        long t4 = t3;
        if (ranker == null) {
            result = new Recommendation(trackIds(hits), hits.scores());
        } else {
            Candidates found = features(uid, history, hits);
            t4 = timed ? System.nanoTime() : 0;
            result = best(found, k);
        }
        if (timed) {
            event.historyNanos = t1 - t0;
            event.encodeNanos = t2 - t1;
            event.retrieveNanos = t3 - t2;
            event.featureNanos = t4 - t3;
            event.rankNanos = ranker == null ? 0 : System.nanoTime() - t4;
            event.candidates = hits.size();
            event.returned = result.tracks().length;
        }
        event.commit();
        return result;
    }

    /** Scores the candidates with the ranker and keeps the k best. */
    private Recommendation best(Candidates found, int k) {
        int n = found.size();
        double[] scores = new double[n];
        ranker.score(found.features(), n, scores);

        // Move the best remaining candidate to the front, k times. Equal scores keep retrieval order.
        int[] order = new int[n];
        for (int i = 0; i < n; i++) {
            order[i] = i;
        }
        int kept = Math.min(k, n);
        int[] tracks = new int[kept];
        float[] ranked = new float[kept];
        for (int i = 0; i < kept; i++) {
            int best = i;
            for (int j = i + 1; j < n; j++) {
                double a = scores[order[j]];
                double b = scores[order[best]];
                if (a > b || (a == b && order[j] < order[best])) {
                    best = j;
                }
            }
            int chosen = order[best];
            order[best] = order[i];
            order[i] = chosen;
            tracks[i] = found.tracks()[chosen];
            ranked[i] = (float) scores[chosen];
        }
        return new Recommendation(tracks, ranked);
    }

    /**
     * The n tracks retrieval finds for the listener, with the ranker's features
     * for each. {@link #recommend} scores exactly this, and the feature log
     * records exactly this, so training and serving read the same numbers.
     */
    public Candidates candidates(int uid, int n) {
        History history = history(uid);
        return history == null ? Candidates.EMPTY
                : features(uid, history, search(history, encoder.encode(history.window()), n));
    }

    /** The listener's recent plays, and the same plays as the model's input. */
    private record History(int[] items, int[] times, int plays, long[] window, int filled) {
    }

    /** Null for a listener with no play of a track the model knows. */
    private History history(int uid) {
        int size = store.features().window();
        int[] items = new int[size];
        int[] times = new int[size];
        int plays;
        lock.readLock().lock();
        try {
            plays = store.features().recentPlays(uid, items, times);
        } finally {
            lock.readLock().unlock();
        }

        // Fill the model's window from the newest play backwards, skipping tracks it has never seen.
        int length = encoder.length();
        long[] window = new long[length];
        int filled = 0;
        for (int i = plays - 1; i >= 0 && filled < length; i--) {
            int row = catalogue.rowOf(items[i]);
            if (row >= 0) {
                window[length - 1 - filled++] = row + 1;
            }
        }
        return filled == 0 ? null : new History(items, times, plays, window, filled);
    }

    private Hits search(History history, float[] taste, int k) {
        long[] window = history.window();
        int length = window.length;
        int skip = Math.min(skipRecent, history.filled());
        IntPredicate allowed = skip == 0 ? null : row -> {
            for (int i = length - skip; i < length; i++) {
                if (window[i] == row + 1) {
                    return false;
                }
            }
            return true;
        };
        return retriever.search(taste, k, allowed);
    }

    private Candidates features(int uid, History history, Hits hits) {
        int[] tracks = trackIds(hits);
        float[] features = new float[tracks.length * featureSet.count()];
        lock.readLock().lock();
        try {
            FeatureStore live = store.features();
            featureSet.fill(live, uid, history.items(), history.times(), history.plays(), tracks, hits.scores(),
                    features);
        } finally {
            lock.readLock().unlock();
        }
        return new Candidates(tracks, hits.scores(), features, featureSet.count());
    }

    private int[] trackIds(Hits hits) {
        int[] tracks = new int[hits.size()];
        for (int i = 0; i < tracks.length; i++) {
            tracks[i] = catalogue.trackId(hits.rows()[i]);
        }
        return tracks;
    }

    @Override
    public void close() throws IOException {
        lock.writeLock().lock();
        try {
            store.close();
        } finally {
            lock.writeLock().unlock();
        }
    }
}
