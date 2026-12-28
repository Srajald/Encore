package dev.encore.bench;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

class OpenLoopTest {

    private static final double MILLIS = 1e6;

    @Test
    void anEasyLoadIsAnsweredOnTime() throws InterruptedException {
        OpenLoop.Result result = OpenLoop.run(index -> 0, 200, 0.5, 5, 4, 1);
        assertEquals(100, result.planned());
        assertEquals(100, result.completed());
        assertEquals(0, result.errors());
        assertEquals(0, result.abandoned());
        // The last request is due at 495 ms, so the run cannot have gone faster than the rate asked for.
        assertTrue(result.achievedRate() <= 100 / 0.495 + 1, "achieved " + result.achievedRate());
        assertTrue(result.latency()[0].getValueAtPercentile(50) < 50 * MILLIS);
    }

    @Test
    void waitingBehindASlowRequestCountsAsLatency() throws InterruptedException {
        // One sender and a service that takes 20 ms can answer 50 a second. Asked for 100 a second,
        // each request starts later than the one before. Timed from the send, every request would
        // look like 20 ms; timed from when it was due, the backlog shows.
        OpenLoop.Result result = OpenLoop.run(index -> {
            Thread.sleep(20);
            return 0;
        }, 100, 0.5, 30, 1, 1);
        assertEquals(50, result.completed());
        assertTrue(result.latency()[0].getValueAtPercentile(50) > 150 * MILLIS,
                "median " + result.latency()[0].getValueAtPercentile(50) / MILLIS + " ms");
        assertTrue(result.latency()[0].getMaxValue() > 400 * MILLIS);
        assertTrue(result.achievedRate() < 70, "achieved " + result.achievedRate());
    }

    @Test
    void failuresAreCountedAndKindsAreTimedApart() throws InterruptedException {
        OpenLoop.Result result = OpenLoop.run(index -> {
            if (index % 4 == 0) {
                throw new IllegalStateException("refused");
            }
            return index % 2 == 0 ? 0 : 1;
        }, 400, 0.25, 5, 2, 2);
        assertEquals(100, result.planned());
        assertEquals(25, result.errors());
        assertEquals(25, result.latency()[0].getTotalCount());
        assertEquals(50, result.latency()[1].getTotalCount());
        assertEquals(0, result.abandoned());
    }

    @Test
    void aRunThatFallsHopelesslyBehindGivesUp() throws InterruptedException {
        // 40 requests of 50 ms each would take two seconds from one sender; the run allows 0.3.
        OpenLoop.Result result = OpenLoop.run(index -> {
            Thread.sleep(50);
            return 0;
        }, 200, 0.2, 0.1, 1, 1);
        assertEquals(40, result.planned());
        assertTrue(result.completed() < 15, "completed " + result.completed());
        assertEquals(40 - result.completed(), result.abandoned());
    }
}
