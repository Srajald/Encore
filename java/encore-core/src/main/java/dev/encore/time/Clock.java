package dev.encore.time;

/** The only source of time for serving code, so that a replay can run on recorded time. */
public interface Clock {

    /** Seconds, on the same scale as event timestamps. */
    long now();

    static Clock system() {
        return () -> System.currentTimeMillis() / 1000;
    }
}
