package dev.encore.replay;

import dev.encore.event.Event;
import dev.encore.event.EventFile;
import dev.encore.rank.FeatureLog;
import dev.encore.recommend.Candidates;
import dev.encore.recommend.Engine;
import dev.encore.time.SimulatedClock;
import java.io.IOException;
import java.util.BitSet;

/**
 * Produces the ranker's training data by replaying events through the engine,
 * the way the test day is later scored.
 *
 * <p>For each of several consecutive days it applies every event up to the
 * gap before the day starts, moves the clock to the start of the day, and asks
 * the engine for each known listener's candidates. The candidates and their
 * features go to the feature log exactly as the engine computed them. What
 * each listener then played during that day is the label, which the trainer
 * joins on afterwards; nothing from the day is visible when the row is written.
 *
 * <p>The retrieval model behind the engine must not have been trained on the
 * days logged here. Otherwise its scores would look better in the log than
 * they will on days it has not seen, and the ranker would learn to trust them
 * too much.
 */
public final class TrainingLog {

    /**
     * @param requests listeners asked, over all days
     * @param rows     candidates written
     * @param digest   hash of every row written; equal digests mean identical logs
     */
    public record Result(int days, long requests, long rows, long digest) {
    }

    private final EventFile events;
    private final Engine engine;
    private final SimulatedClock clock;
    private final int firstDay;
    private final int days;
    private final int dayLength;
    private final int gap;
    private final int candidates;
    private final int oneIn;

    /**
     * @param firstDay   start of the first day to log
     * @param candidates how many tracks to retrieve per request
     * @param oneIn      ask one listener in this many each day, chosen by a hash; 1 asks everyone
     */
    public TrainingLog(EventFile events, Engine engine, SimulatedClock clock, int firstDay, int days,
                       int dayLength, int gap, int candidates, int oneIn) {
        this.events = events;
        this.engine = engine;
        this.clock = clock;
        this.firstDay = firstDay;
        this.days = days;
        this.dayLength = dayLength;
        this.gap = gap;
        this.candidates = candidates;
        this.oneIn = oneIn;
    }

    public Result run(FeatureLog log) throws IOException {
        BitSet known = new BitSet();
        long digest = 0;
        int request = 0;
        int next = 0;
        for (int day = 0; day < days; day++) {
            int start = firstDay + day * dayLength;
            // Events are time-sorted, so this stops at the first one inside the gap.
            for (; next < events.count() && events.ts(next) < start - gap; next++) {
                Event event = events.get(next);
                if (event.ts() > clock.now()) {
                    clock.advanceTo(event.ts());
                }
                engine.accept(event);
                if (event.isPositiveListen()) {
                    known.set(event.uid());
                }
            }
            clock.advanceTo(start);
            for (int uid = known.nextSetBit(0); uid >= 0; uid = known.nextSetBit(uid + 1)) {
                if (oneIn > 1 && Long.remainderUnsigned(mix(((long) day << 32) | uid), oneIn) != 0) {
                    continue;
                }
                Candidates found = engine.candidates(uid, candidates);
                if (found.size() == 0) {
                    continue;
                }
                log.append(request, uid, start, found.tracks(), found.features());
                digest = digest * 0x100000001B3L + uid;
                for (int track : found.tracks()) {
                    digest = digest * 0x100000001B3L + track;
                }
                for (float value : found.features()) {
                    digest = digest * 0x100000001B3L + Float.floatToIntBits(value);
                }
                request++;
            }
        }
        return new Result(days, request, log.rows(), digest);
    }

    private static long mix(long z) {
        z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
        z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
        return z ^ (z >>> 31);
    }
}
