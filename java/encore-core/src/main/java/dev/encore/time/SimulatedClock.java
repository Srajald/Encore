package dev.encore.time;

/** A clock the replay harness moves by hand. Time never runs backwards. */
public final class SimulatedClock implements Clock {

    private volatile long now;

    public SimulatedClock(long start) {
        this.now = start;
    }

    @Override
    public long now() {
        return now;
    }

    public void advanceTo(long time) {
        if (time < now) {
            throw new ClockViolationException("clock is at " + now + " and cannot move back to " + time);
        }
        now = time;
    }
}
