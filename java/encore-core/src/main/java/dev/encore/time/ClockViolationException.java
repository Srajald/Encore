package dev.encore.time;

/** Something tried to see or record the future, or to rewrite the past. */
public final class ClockViolationException extends RuntimeException {

    private static final long serialVersionUID = 1L;

    public ClockViolationException(String message) {
        super(message);
    }
}
