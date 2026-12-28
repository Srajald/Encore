package dev.encore.event;

import java.nio.ByteBuffer;

/**
 * One listener action. The 16-byte little-endian encoding is the record layout
 * of the event file (docs/event-file.md), so Python and Java share it.
 * Ids and timestamps are unsigned 32-bit on disk and must stay below 2^31 here.
 */
public record Event(int ts, int uid, int item, int trackLen, int ratio, int type, boolean organic) {

    public static final int BYTES = 16;

    public static final int LISTEN = 0;
    public static final int LIKE = 1;
    public static final int DISLIKE = 2;
    public static final int UNLIKE = 3;
    public static final int UNDISLIKE = 4;

    /** A listen counts as positive when at least this percent of the track was played. */
    public static final int POSITIVE_RATIO = 50;

    private static final int TYPE_MASK = 0x7F;
    private static final int ORGANIC_BIT = 0x80;

    public static Event listen(int ts, int uid, int item, int ratio) {
        return new Event(ts, uid, item, 0, ratio, LISTEN, true);
    }

    public boolean isPositiveListen() {
        return type == LISTEN && ratio >= POSITIVE_RATIO;
    }

    /** Writes 16 bytes at the buffer's position. The buffer must be little-endian. */
    public void write(ByteBuffer out) {
        out.putInt(ts).putInt(uid).putInt(item).putShort((short) trackLen)
                .put((byte) ratio).put((byte) (type | (organic ? ORGANIC_BIT : 0)));
    }

    /** Reads 16 bytes at an absolute offset. The buffer must be little-endian. */
    public static Event read(ByteBuffer in, int offset) {
        int flags = in.get(offset + 15);
        return new Event(in.getInt(offset), in.getInt(offset + 4), in.getInt(offset + 8),
                in.getShort(offset + 12) & 0xFFFF, in.get(offset + 14) & 0xFF,
                flags & TYPE_MASK, (flags & ORGANIC_BIT) != 0);
    }
}
