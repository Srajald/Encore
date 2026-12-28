package dev.encore.bench;

import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.LockSupport;
import org.HdrHistogram.Histogram;
import org.HdrHistogram.Recorder;

/**
 * Sends requests at a fixed rate and measures how late each answer is.
 *
 * <p>Request number i is due at a time fixed in advance: the start plus i
 * divided by the rate. Its latency runs from that due time to its answer, not
 * from the moment it was actually sent. So when the system under test stalls,
 * the requests that pile up behind the stall are charged for their wait, as
 * real callers would be. Timing only from the send would leave that wait out
 * and make a stalling system look fast (the mistake known as coordinated omission).
 *
 * <p>A fixed pool of threads sends the requests. While the system keeps up,
 * a thread is always free when a request falls due. Once it cannot keep up,
 * every thread is busy, requests start late, and both the latency and the
 * achieved rate show it.
 */
final class OpenLoop {

    /** Latencies above this are recorded as this. */
    static final long MAX_NANOS = 60_000_000_000L;

    /** One request. Returns which kind it was, so kinds can be timed separately; throws if it failed. */
    interface Task {
        int send(long index) throws Exception;
    }

    /**
     * @param planned    requests that were due within the run
     * @param errors     requests that failed; these are not in the histograms
     * @param latency    one histogram per kind of request, in nanoseconds from the due time
     * @param seconds    from the first due time to the last answer
     */
    record Result(double targetRate, long planned, long errors, Histogram[] latency, double seconds) {

        long completed() {
            long total = 0;
            for (Histogram histogram : latency) {
                total += histogram.getTotalCount();
            }
            return total;
        }

        double achievedRate() {
            return completed() / seconds;
        }

        /** Requests never sent because the run was already far behind when it gave up. */
        long abandoned() {
            return planned - completed() - errors;
        }
    }

    private OpenLoop() {
    }

    /**
     * @param rate         requests per second
     * @param seconds      how long requests keep falling due
     * @param graceSeconds how long after that the run may go on working through a backlog before giving up
     * @param kinds        how many kinds of request the task reports
     */
    static Result run(Task task, double rate, double seconds, double graceSeconds, int threads, int kinds)
            throws InterruptedException {
        long planned = Math.max(1, Math.round(rate * seconds));
        double interval = 1e9 / rate;
        Recorder[] recorders = new Recorder[kinds];
        for (int kind = 0; kind < kinds; kind++) {
            recorders[kind] = new Recorder(MAX_NANOS, 3);
        }
        AtomicLong next = new AtomicLong();
        AtomicLong errors = new AtomicLong();
        AtomicLong lastAnswer = new AtomicLong();
        long start = System.nanoTime() + 20_000_000;   // a moment for every thread to be up and waiting
        long giveUp = start + (long) ((seconds + graceSeconds) * 1e9);

        Thread[] workers = new Thread[threads];
        for (int t = 0; t < threads; t++) {
            workers[t] = new Thread(() -> {
                while (true) {
                    long index = next.getAndIncrement();
                    if (index >= planned) {
                        return;
                    }
                    long due = start + (long) (index * interval);
                    waitUntil(due);
                    if (System.nanoTime() > giveUp) {
                        return;
                    }
                    try {
                        int kind = task.send(index);
                        long now = System.nanoTime();
                        recorders[kind].recordValue(Math.min(MAX_NANOS, Math.max(0, now - due)));
                        lastAnswer.accumulateAndGet(now, Math::max);
                    } catch (Exception failed) {
                        errors.incrementAndGet();
                    }
                }
            }, "load-" + t);
            workers[t].setDaemon(true);
            workers[t].start();
        }
        for (Thread worker : workers) {
            worker.join();
        }
        Histogram[] latency = new Histogram[kinds];
        for (int kind = 0; kind < kinds; kind++) {
            latency[kind] = recorders[kind].getIntervalHistogram();
        }
        double elapsed = Math.max(lastAnswer.get() - start, 1) / 1e9;
        return new Result(rate, planned, errors.get(), latency, elapsed);
    }

    /** Sleeps until shortly before the time, then spins, because a sleeping thread wakes late by a variable amount. */
    private static void waitUntil(long time) {
        while (true) {
            long wait = time - System.nanoTime();
            if (wait <= 0) {
                return;
            }
            if (wait > 200_000) {
                LockSupport.parkNanos(wait - 100_000);
            } else {
                Thread.onSpinWait();
            }
        }
    }
}
