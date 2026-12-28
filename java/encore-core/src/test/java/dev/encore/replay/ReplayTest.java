package dev.encore.replay;

import static org.junit.jupiter.api.Assertions.assertEquals;

import dev.encore.TestFiles;
import dev.encore.event.Event;
import dev.encore.event.EventFile;
import dev.encore.recommend.Engine;
import dev.encore.recommend.TestWorld;
import dev.encore.time.SimulatedClock;
import java.io.IOException;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;

class ReplayTest {

    private static final int TEST_START = 1000;
    private static final int GAP = 100;

    /**
     * Training ends at 900. Listener 1 has played 100 then 101, listener 2 has played 102.
     * Listener 1 plays 120 in the gap, which the frozen lists must not know about.
     */
    private static final Event[] EVENTS = {
        Event.listen(10, 1, 100, 100),
        Event.listen(20, 1, 101, 100),
        Event.listen(30, 2, 102, 100),
        Event.listen(950, 1, 120, 100),
        Event.listen(1010, 1, 120, 100),
        Event.listen(1020, 1, 125, 100),
        Event.listen(1030, 2, 102, 100),
        Event.listen(1040, 3, 100, 100),   // a listener unknown before the test day is not scored
        Event.listen(1050, 1, 100, 10),    // too short to count as a play
    };

    private static Replay.Result replay(boolean streaming) throws IOException {
        return replay(streaming, EVENTS);
    }

    private static Replay.Result replay(boolean streaming, Event[] events) throws IOException {
        Path dir = TestFiles.tempDir();
        try {
            Path file = dir.resolve("events.bin");
            TestFiles.writeEvents(file, events);
            SimulatedClock clock = new SimulatedClock(0);
            try (Engine engine = TestWorld.engine(dir.resolve("state"), clock, 0)) {
                return new Replay(EventFile.open(file), engine, clock, TEST_START, GAP).run(streaming);
            }
        } finally {
            TestFiles.delete(dir);
        }
    }

    @Test
    void benchmarkModeScoresListsFrozenBeforeTheGap() throws IOException {
        Replay.Result result = replay(false);
        assertEquals(2, result.listeners());
        assertEquals(3, result.trainTracks());
        assertEquals(3, result.testPlays());
        assertEquals(2, result.requests());

        // Listener 1's list is 101, 100, then unplayed tracks in id order, so the test
        // plays 120 and 125 sit at positions 20 and 25. Listener 2's play of 102 is first.
        double d20 = RankingMetrics.discount(20);
        double d25 = RankingMetrics.discount(25);
        double ideal = RankingMetrics.discount(0) + RankingMetrics.discount(1);
        assertEquals(0.5, result.benchmark().get("recall@10"), 1e-12);
        assertEquals(0.5, result.benchmark().get("ndcg@10"), 1e-12);
        assertEquals(1.0, result.benchmark().get("recall@100"), 1e-12);
        assertEquals(((d20 + d25) / ideal + 1) / 2, result.benchmark().get("ndcg@100"), 1e-12);
    }

    @Test
    void streamingModeSeesEachPlayOnlyAfterItIsScored() throws IOException {
        Replay.Result result = replay(true);
        assertEquals(5, result.requests());
        // Fresh lists know about the gap play of 120, so that test play is found; 125 is never
        // played before it is scored, so it is missed either way; 102 is found either way.
        assertEquals(2.0 / 3, result.fresh().get("hit@10"), 1e-12);
        assertEquals(1.0 / 3, result.frozen().get("hit@10"), 1e-12);
        assertEquals(1.0, result.fresh().get("hit@100"), 1e-12);
    }

    @Test
    void organicAndRecommendedPlaysAreScoredSeparately() throws IOException {
        // The same day, but listener 1's play of 125 and listener 2's play of 102 came from recommendations.
        Event[] events = EVENTS.clone();
        events[5] = new Event(1020, 1, 125, 0, 100, Event.LISTEN, false);
        events[6] = new Event(1030, 2, 102, 0, 100, Event.LISTEN, false);
        Replay.Result result = replay(true, events);

        assertEquals(replay(true).benchmark(), result.benchmark());   // the flag changes nothing overall
        assertEquals(3, result.all().plays());
        assertEquals(2, result.all().listeners());

        // Organic: only listener 1's play of 120, which the frozen list has at position 20.
        assertEquals(1, result.organic().plays());
        assertEquals(1, result.organic().listeners());
        assertEquals(0.0, result.organic().benchmark().get("recall@10"), 1e-12);
        assertEquals(RankingMetrics.discount(20), result.organic().benchmark().get("ndcg@100"), 1e-12);
        assertEquals(1.0, result.organic().fresh().get("hit@10"), 1e-12);
        assertEquals(0.0, result.organic().frozen().get("hit@10"), 1e-12);

        // Recommended: 125 is missed and 102 is found, frozen or fresh.
        assertEquals(2, result.recommended().plays());
        assertEquals(2, result.recommended().listeners());
        assertEquals(0.5, result.recommended().benchmark().get("ndcg@10"), 1e-12);
        assertEquals(0.5, result.recommended().fresh().get("hit@10"), 1e-12);
        assertEquals(0.5, result.recommended().frozen().get("hit@10"), 1e-12);
    }

    @Test
    void twoReplaysGiveIdenticalOutput() throws IOException {
        Replay.Result first = replay(true);
        Replay.Result second = replay(true);
        assertEquals(first.digest(), second.digest());
        assertEquals(first.benchmark(), second.benchmark());
        assertEquals(first.fresh(), second.fresh());
    }
}
