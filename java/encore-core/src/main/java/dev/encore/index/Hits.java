package dev.encore.index;

/** Search results, best first. A row is a track's position in the index. */
public record Hits(int[] rows, float[] scores) {

    public int size() {
        return rows.length;
    }
}
