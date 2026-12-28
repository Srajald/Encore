package dev.encore.replay;

import dev.encore.event.Event;
import dev.encore.event.EventFile;
import dev.encore.recommend.Engine;
import dev.encore.recommend.Recommendation;
import dev.encore.time.SimulatedClock;
import java.io.IOException;
import java.util.Arrays;
import java.util.BitSet;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Feeds recorded events through the engine on a simulated clock and scores
 * what it recommends, so accuracy is measured on the code that serves requests.
 *
 * <p>Benchmark mode follows the offline protocol: apply every event up to the
 * gap before the test day, then ask once for each listener seen so far and
 * score the lists against that listener's plays on the test day.
 *
 * <p>Streaming mode then continues through the test day as live traffic would:
 * before each positive listen it asks for that listener's recommendations,
 * records whether the track about to be played is among them, and only then
 * applies the event. The same plays are also scored against the lists frozen
 * at the start of the day, which shows what up-to-the-minute history adds.
 *
 * <p>Every result is also given for two parts of the test day: plays the
 * listener chose themselves (organic) and plays that came from the service's
 * own recommendations. The requests are the same; only the plays they are
 * scored against differ. A model can look good simply by predicting what the
 * old recommender already pushed, and the split shows how much of a score is that.
 *
 * <p>Listener and track ids index bit sets here, so they must be small
 * non-negative numbers, as they are in Yambda.
 */
public final class Replay {

    /**
     * Scores against one set of test-day plays.
     *
     * @param benchmark  NDCG, Recall and Coverage at 10 and 100 for the frozen lists
     * @param fresh      share of the plays found in the top 10 and top 100 when asked just before the play
     * @param frozen     the same, using the lists from the start of the test day
     * @param listeners  listeners with at least one such play
     * @param plays      how many such plays were scored
     */
    public record Slice(Map<String, Double> benchmark, Map<String, Double> fresh, Map<String, Double> frozen,
                        int listeners, int plays) {
    }

    /**
     * @param all          scored against every test-day play
     * @param organic      against plays the listener chose themselves
     * @param recommended  against plays that came from recommendations
     * @param listeners    listeners given a list
     * @param requests     recommendations asked for, in both modes together
     * @param digest       hash of every list returned, in order; equal digests mean identical output
     */
    public record Result(Slice all, Slice organic, Slice recommended, int listeners, int trainTracks,
                         long requests, long digest) {

        public Map<String, Double> benchmark() {
            return all.benchmark();
        }

        public Map<String, Double> fresh() {
            return all.fresh();
        }

        public Map<String, Double> frozen() {
            return all.frozen();
        }

        public int testPlays() {
            return all.plays();
        }
    }

    private static final int[] KS = {10, 100};
    private static final int SLICES = 3;   // every play, organic plays, recommended plays

    private final EventFile events;
    private final Engine engine;
    private final SimulatedClock clock;
    private final int testStart;
    private final int gap;
    private long digest;
    private long requests;

    /** The clock must be the one the engine's store reads, and must not be ahead of the first event. */
    public Replay(EventFile events, Engine engine, SimulatedClock clock, int testStart, int gap) {
        this.events = events;
        this.engine = engine;
        this.clock = clock;
        this.testStart = testStart;
        this.gap = gap;
    }

    public Result run(boolean streaming) throws IOException {
        int width = KS[KS.length - 1];
        int trainEnd = firstAtOrAfter(testStart - gap);
        int testBegin = firstAtOrAfter(testStart);

        BitSet known = new BitSet();
        BitSet trainTracks = new BitSet();
        for (int i = 0; i < trainEnd; i++) {
            Event event = events.get(i);
            clock.advanceTo(event.ts());
            engine.accept(event);
            if (event.isPositiveListen()) {
                known.set(event.uid());
                trainTracks.set(event.item());
            }
        }

        clock.advanceTo(testStart);
        int[] listeners = known.stream().toArray();
        int[][] ranked = new int[listeners.length][];
        for (int u = 0; u < listeners.length; u++) {
            ranked[u] = ask(listeners[u], width);
        }

        // Each listener's test-day plays, three times over: all of them, the organic ones, the recommended ones.
        int[][][] targets = new int[SLICES][listeners.length][];
        int[][] targetCount = new int[SLICES][listeners.length];
        int[] plays = new int[SLICES];
        int[] withPlays = new int[SLICES];
        for (int pass = 0; pass < 2; pass++) {
            for (int i = testBegin; i < events.count(); i++) {
                Event event = events.get(i);
                int u = event.isPositiveListen() ? Arrays.binarySearch(listeners, event.uid()) : -1;
                if (u < 0) {
                    continue;
                }
                for (int slice : new int[] {0, sliceOf(event)}) {
                    if (pass == 0) {
                        targetCount[slice][u]++;
                    } else {
                        if (targets[slice][u] == null) {
                            targets[slice][u] = new int[targetCount[slice][u]];
                            targetCount[slice][u] = 0;
                            withPlays[slice]++;
                        }
                        targets[slice][u][targetCount[slice][u]++] = event.item();
                        plays[slice]++;
                    }
                }
            }
        }

        int[][] freshHits = new int[SLICES][KS.length];
        int[][] frozenHits = new int[SLICES][KS.length];
        if (streaming) {
            for (int i = trainEnd; i < testBegin; i++) {
                engine.accept(events.get(i));
            }
            for (int i = testBegin; i < events.count(); i++) {
                Event event = events.get(i);
                clock.advanceTo(event.ts());
                int u = event.isPositiveListen() ? Arrays.binarySearch(listeners, event.uid()) : -1;
                if (u >= 0) {
                    int freshRank = rank(ask(event.uid(), width), event.item());
                    int frozenRank = rank(ranked[u], event.item());
                    for (int slice : new int[] {0, sliceOf(event)}) {
                        for (int k = 0; k < KS.length; k++) {
                            freshHits[slice][k] += freshRank < KS[k] ? 1 : 0;
                            frozenHits[slice][k] += frozenRank < KS[k] ? 1 : 0;
                        }
                    }
                }
                engine.accept(event);
            }
        }

        Slice[] slices = new Slice[SLICES];
        for (int slice = 0; slice < SLICES; slice++) {
            Map<String, Double> fresh = new LinkedHashMap<>();
            Map<String, Double> frozen = new LinkedHashMap<>();
            for (int k = 0; streaming && k < KS.length; k++) {
                fresh.put("hit@" + KS[k], (double) freshHits[slice][k] / plays[slice]);
                frozen.put("hit@" + KS[k], (double) frozenHits[slice][k] / plays[slice]);
            }
            slices[slice] = new Slice(RankingMetrics.evaluate(ranked, targets[slice], trainTracks.cardinality(), KS),
                    fresh, frozen, withPlays[slice], plays[slice]);
        }
        return new Result(slices[0], slices[1], slices[2], listeners.length, trainTracks.cardinality(), requests,
                digest);
    }

    /** 1 for a play the listener chose themselves, 2 for one that came from a recommendation. */
    private static int sliceOf(Event event) {
        return event.organic() ? 1 : 2;
    }

    private int[] ask(int uid, int width) {
        Recommendation recommendation = engine.recommend(uid, width);
        requests++;
        digest = digest * 0x100000001B3L + uid;
        for (int track : recommendation.tracks()) {
            digest = digest * 0x100000001B3L + track;
        }
        return recommendation.tracks();
    }

    /** Position of the track in the list, or a number past any list when it is absent. */
    private static int rank(int[] tracks, int wanted) {
        for (int i = 0; i < tracks.length; i++) {
            if (tracks[i] == wanted) {
                return i;
            }
        }
        return Integer.MAX_VALUE;
    }

    private int firstAtOrAfter(int time) {
        int low = 0;
        int high = events.count();
        while (low < high) {
            int mid = (low + high) >>> 1;
            if (events.ts(mid) < time) {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        return low;
    }
}
