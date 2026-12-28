package dev.encore.features;

import java.util.Arrays;

/**
 * Hash map from a long key to a dense slot number (0, 1, 2, ... in order of
 * first appearance). Callers keep their values in plain arrays indexed by slot,
 * so nothing is boxed.
 */
final class SlotMap {

    private int[] cells = new int[1024];   // slot + 1, or 0 when empty
    private long[] keys = new long[512];   // key of each slot
    private int size;

    int size() {
        return size;
    }

    long key(int slot) {
        return keys[slot];
    }

    /** The key's slot, or -1 if it has none. */
    int get(long key) {
        int mask = cells.length - 1;
        for (int i = spread(key) & mask; ; i = (i + 1) & mask) {
            int cell = cells[i];
            if (cell == 0) {
                return -1;
            }
            if (keys[cell - 1] == key) {
                return cell - 1;
            }
        }
    }

    /** The key's slot, giving it the next free one if it has none. */
    int getOrAdd(long key) {
        int found = get(key);
        if (found >= 0) {
            return found;
        }
        if (size == keys.length) {
            keys = Arrays.copyOf(keys, size * 2);
            cells = new int[cells.length * 2];
            for (int slot = 0; slot < size; slot++) {
                place(keys[slot], slot);
            }
        }
        keys[size] = key;
        place(key, size);
        return size++;
    }

    private void place(long key, int slot) {
        int mask = cells.length - 1;
        int i = spread(key) & mask;
        while (cells[i] != 0) {
            i = (i + 1) & mask;
        }
        cells[i] = slot + 1;
    }

    private static int spread(long key) {
        long h = key * 0x9E3779B97F4A7C15L;
        return (int) (h ^ (h >>> 32));
    }
}
