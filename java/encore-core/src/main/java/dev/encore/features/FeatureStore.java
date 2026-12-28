package dev.encore.features;

import dev.encore.event.Event;
import dev.encore.time.Clock;
import dev.encore.time.ClockViolationException;
import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Arrays;
import java.util.zip.CRC32C;
import java.util.zip.CheckedOutputStream;

/**
 * Live features, updated on every event and held in memory on primitive arrays:
 * each listener's recent plays, time-decayed play counts per track, and how
 * often each listener has played each artist. Only positive listens (at least
 * half the track played) change features.
 *
 * <p>The store cannot see the future. An event stamped later than the clock is
 * refused, events must arrive in time order, and every read checks that the
 * clock has not fallen behind the newest event held. A feature therefore never
 * includes anything that happened after the moment it is read.
 *
 * <p>The same events applied in the same order give the same {@link #stateHash},
 * bit for bit, on any machine. That is how a store rebuilt from the log or from
 * a snapshot is shown to equal the one that was running.
 *
 * <p>Threading: reads may run concurrently with each other. {@link #apply} must
 * not run concurrently with anything; the caller serialises it.
 */
public final class FeatureStore {

    private static final int SNAPSHOT_MAGIC = 0x454E4353;   // "ENCS"
    private static final int SNAPSHOT_VERSION = 1;

    private final Clock clock;
    private final FeatureConfig config;
    private final ArtistMap artists;
    private final int window;
    private final int horizons;
    private final double[] decayPerSecond;

    private final SlotMap listeners = new SlotMap();
    private int[][] ringItems = new int[16][];   // per listener: circular buffer of track ids
    private int[][] ringTimes = new int[16][];   // and when each was played
    private long[] listenerPlays = new long[16];

    private final SlotMap tracks = new SlotMap();
    private int[] trackPlays = new int[16];
    private int[] trackUpdated = new int[16];    // time the decayed counters were last brought forward
    private double[] trackDecayed;               // horizons values per track

    private final SlotMap pairs = new SlotMap(); // key: listener id in the high half, artist id in the low half
    private int[] pairPlays = new int[16];

    private long applied;
    private int appliedThrough;

    public FeatureStore(Clock clock, FeatureConfig config, ArtistMap artists) {
        this.clock = clock;
        this.config = config;
        this.artists = artists;
        this.window = config.window();
        this.horizons = config.decayHours().length;
        this.decayPerSecond = new double[horizons];
        for (int h = 0; h < horizons; h++) {
            decayPerSecond[h] = Math.log(0.9) / (3600.0 * config.decayHours()[h]);
        }
        this.trackDecayed = new double[16 * horizons];
    }

    /** How many recent plays are kept per listener. */
    public int window() {
        return window;
    }

    public FeatureConfig config() {
        return config;
    }

    /** Number of events applied so far. Applied in log order, this is the next log record to apply. */
    public long applied() {
        return applied;
    }

    /** Timestamp of the newest event applied. */
    public int appliedThrough() {
        return appliedThrough;
    }

    /** Refuses an event from the future or from before the newest one already applied. */
    public void check(Event event) {
        long now = clock.now();
        if (event.ts() > now) {
            throw new ClockViolationException("event at " + event.ts() + " is ahead of the clock at " + now);
        }
        checkOrder(event);
    }

    public void apply(Event event) {
        check(event);
        update(event);
    }

    /** Applies an event read back from the log, which was checked against the clock when first accepted. */
    void applyRecovered(Event event) {
        checkOrder(event);
        update(event);
    }

    private void checkOrder(Event event) {
        if (event.ts() < appliedThrough) {
            throw new ClockViolationException(
                    "event at " + event.ts() + " is older than the newest applied event at " + appliedThrough);
        }
    }

    private void update(Event event) {
        applied++;
        appliedThrough = event.ts();
        if (!event.isPositiveListen()) {
            return;
        }
        int listener = listeners.getOrAdd(event.uid());
        if (listener == listenerPlays.length) {
            int grown = listener * 2;
            ringItems = Arrays.copyOf(ringItems, grown);
            ringTimes = Arrays.copyOf(ringTimes, grown);
            listenerPlays = Arrays.copyOf(listenerPlays, grown);
        }
        if (ringItems[listener] == null) {
            ringItems[listener] = new int[window];
            ringTimes[listener] = new int[window];
        }
        int at = (int) (listenerPlays[listener]++ % window);
        ringItems[listener][at] = event.item();
        ringTimes[listener][at] = event.ts();

        int track = tracks.getOrAdd(event.item());
        if (track == trackPlays.length) {
            int grown = track * 2;
            trackPlays = Arrays.copyOf(trackPlays, grown);
            trackUpdated = Arrays.copyOf(trackUpdated, grown);
            trackDecayed = Arrays.copyOf(trackDecayed, grown * horizons);
        }
        int age = event.ts() - trackUpdated[track];
        for (int h = 0; h < horizons; h++) {
            trackDecayed[track * horizons + h] = trackDecayed[track * horizons + h] * decay(h, age) + 1;
        }
        trackUpdated[track] = event.ts();
        trackPlays[track]++;

        int artist = artists.artistOf(event.item());
        if (artist != ArtistMap.UNKNOWN) {
            int pair = pairs.getOrAdd(pairKey(event.uid(), artist));
            if (pair == pairPlays.length) {
                pairPlays = Arrays.copyOf(pairPlays, pair * 2);
            }
            pairPlays[pair]++;
        }
    }

    /** StrictMath gives the same bits on every machine, which the state hash depends on. */
    private double decay(int horizon, long age) {
        return StrictMath.exp(decayPerSecond[horizon] * age);
    }

    private static long pairKey(int uid, int artist) {
        return ((long) uid << 32) | (artist & 0xFFFFFFFFL);
    }

    /** The clock's time, after checking that the store holds nothing newer. Every read goes through this. */
    public long now() {
        long now = clock.now();
        if (now < appliedThrough) {
            throw new ClockViolationException(
                    "read at " + now + " would see events up to " + appliedThrough);
        }
        return now;
    }

    /**
     * Copies the listener's most recent plays into the arrays, oldest first,
     * and returns how many were copied (at most the window, at most the arrays' length).
     */
    public int recentPlays(int uid, int[] items, int[] times) {
        now();
        int listener = listeners.get(uid);
        if (listener < 0) {
            return 0;
        }
        long plays = listenerPlays[listener];
        int n = (int) Math.min(Math.min(plays, window), items.length);
        for (int i = 0; i < n; i++) {
            int at = (int) ((plays - n + i) % window);
            items[i] = ringItems[listener][at];
            times[i] = ringTimes[listener][at];
        }
        return n;
    }

    /** All positive listens by this listener, including those older than the window. */
    public long listenerPlays(int uid) {
        now();
        int listener = listeners.get(uid);
        return listener < 0 ? 0 : listenerPlays[listener];
    }

    /** When the listener last played the track, or -1 if not within their recent window. */
    public int lastPlayedAt(int uid, int item) {
        now();
        int listener = listeners.get(uid);
        if (listener < 0) {
            return -1;
        }
        long plays = listenerPlays[listener];
        int n = (int) Math.min(plays, window);
        for (int back = 1; back <= n; back++) {
            int at = (int) ((plays - back) % window);
            if (ringItems[listener][at] == item) {
                return ringTimes[listener][at];
            }
        }
        return -1;
    }

    /** All positive listens of the track. */
    public int trackPlays(int item) {
        now();
        int track = tracks.get(item);
        return track < 0 ? 0 : trackPlays[track];
    }

    /** The track's decayed play count as of now, for one of the configured decay rates. */
    public double trackPopularity(int item, int horizon) {
        long now = now();
        int track = tracks.get(item);
        return track < 0 ? 0 : trackDecayed[track * horizons + horizon] * decay(horizon, now - trackUpdated[track]);
    }

    /** How many times the listener has played tracks by this track's artist. */
    public int artistPlays(int uid, int item) {
        now();
        int artist = artists.artistOf(item);
        int pair = artist == ArtistMap.UNKNOWN ? -1 : pairs.get(pairKey(uid, artist));
        return pair < 0 ? 0 : pairPlays[pair];
    }

    /**
     * Hash of everything the store holds. Entries are hashed one by one and
     * summed, so the result does not depend on the order they sit in memory.
     */
    public long stateHash() {
        long hash = mix(applied) + mix(appliedThrough + 0x51ED270BL);
        for (int listener = 0; listener < listeners.size(); listener++) {
            long plays = listenerPlays[listener];
            long h = mix(listeners.key(listener)) ^ plays;
            int n = (int) Math.min(plays, window);
            for (int i = 0; i < n; i++) {
                int at = (int) ((plays - n + i) % window);
                h = mix(h ^ (((long) ringItems[listener][at] << 32) | (ringTimes[listener][at] & 0xFFFFFFFFL)));
            }
            hash += mix(h + 1);
        }
        for (int track = 0; track < tracks.size(); track++) {
            long h = mix(tracks.key(track)) ^ (((long) trackPlays[track] << 32) | (trackUpdated[track] & 0xFFFFFFFFL));
            for (int i = 0; i < horizons; i++) {
                h = mix(h ^ Double.doubleToLongBits(trackDecayed[track * horizons + i]));
            }
            hash += mix(h + 2);
        }
        for (int pair = 0; pair < pairs.size(); pair++) {
            hash += mix((mix(pairs.key(pair)) ^ pairPlays[pair]) + 3);
        }
        return hash;
    }

    private static long mix(long z) {
        z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
        z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
        return z ^ (z >>> 31);
    }

    /**
     * Writes a snapshot: the whole state, its hash and a checksum. It is written
     * to a temporary file and renamed, so a crash never leaves half a snapshot
     * under the final name.
     */
    public void save(Path path) throws IOException {
        Path temp = path.resolveSibling(path.getFileName() + ".tmp");
        CRC32C crc = new CRC32C();
        try (FileOutputStream file = new FileOutputStream(temp.toFile());
             DataOutputStream out = new DataOutputStream(
                     new CheckedOutputStream(new BufferedOutputStream(file, 1 << 16), crc))) {
            out.writeInt(SNAPSHOT_MAGIC);
            out.writeInt(SNAPSHOT_VERSION);
            out.writeInt(window);
            out.writeInt(horizons);
            for (double hours : config.decayHours()) {
                out.writeDouble(hours);
            }
            out.writeLong(applied);
            out.writeInt(appliedThrough);

            out.writeInt(listeners.size());
            for (int listener = 0; listener < listeners.size(); listener++) {
                long plays = listenerPlays[listener];
                out.writeInt((int) listeners.key(listener));
                out.writeLong(plays);
                int n = (int) Math.min(plays, window);
                for (int i = 0; i < n; i++) {
                    int at = (int) ((plays - n + i) % window);
                    out.writeInt(ringItems[listener][at]);
                    out.writeInt(ringTimes[listener][at]);
                }
            }
            out.writeInt(tracks.size());
            for (int track = 0; track < tracks.size(); track++) {
                out.writeInt((int) tracks.key(track));
                out.writeInt(trackPlays[track]);
                out.writeInt(trackUpdated[track]);
                for (int h = 0; h < horizons; h++) {
                    out.writeDouble(trackDecayed[track * horizons + h]);
                }
            }
            out.writeInt(pairs.size());
            for (int pair = 0; pair < pairs.size(); pair++) {
                out.writeLong(pairs.key(pair));
                out.writeInt(pairPlays[pair]);
            }
            out.writeLong(stateHash());
            out.flush();
            out.writeInt((int) crc.getValue());
            out.flush();
            file.getFD().sync();
        }
        Files.move(temp, path, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
    }

    /** Reads a snapshot back. Fails if it is damaged or was written with different settings. */
    public static FeatureStore load(Path path, Clock clock, FeatureConfig config, ArtistMap artists)
            throws IOException {
        verifyChecksum(path);
        FeatureStore store = new FeatureStore(clock, config, artists);
        try (DataInputStream in = new DataInputStream(
                new BufferedInputStream(Files.newInputStream(path), 1 << 16))) {
            boolean same = in.readInt() == SNAPSHOT_MAGIC && in.readInt() == SNAPSHOT_VERSION
                    && in.readInt() == store.window && in.readInt() == store.horizons;
            for (int h = 0; same && h < store.horizons; h++) {
                same = in.readDouble() == config.decayHours()[h];
            }
            if (!same) {
                throw new IOException(path + " is not a snapshot for these feature settings");
            }
            store.applied = in.readLong();
            store.appliedThrough = in.readInt();

            int listenerCount = in.readInt();
            store.ringItems = new int[Math.max(16, listenerCount)][];
            store.ringTimes = new int[Math.max(16, listenerCount)][];
            store.listenerPlays = new long[Math.max(16, listenerCount)];
            for (int i = 0; i < listenerCount; i++) {
                int listener = store.listeners.getOrAdd(in.readInt());
                long plays = in.readLong();
                store.listenerPlays[listener] = plays;
                store.ringItems[listener] = new int[store.window];
                store.ringTimes[listener] = new int[store.window];
                int n = (int) Math.min(plays, store.window);
                for (int k = 0; k < n; k++) {
                    int at = (int) ((plays - n + k) % store.window);
                    store.ringItems[listener][at] = in.readInt();
                    store.ringTimes[listener][at] = in.readInt();
                }
            }
            int trackCount = in.readInt();
            store.trackPlays = new int[Math.max(16, trackCount)];
            store.trackUpdated = new int[Math.max(16, trackCount)];
            store.trackDecayed = new double[Math.max(16, trackCount) * store.horizons];
            for (int i = 0; i < trackCount; i++) {
                int track = store.tracks.getOrAdd(in.readInt());
                store.trackPlays[track] = in.readInt();
                store.trackUpdated[track] = in.readInt();
                for (int h = 0; h < store.horizons; h++) {
                    store.trackDecayed[track * store.horizons + h] = in.readDouble();
                }
            }
            int pairCount = in.readInt();
            store.pairPlays = new int[Math.max(16, pairCount)];
            for (int i = 0; i < pairCount; i++) {
                int pair = store.pairs.getOrAdd(in.readLong());
                store.pairPlays[pair] = in.readInt();
            }
            if (in.readLong() != store.stateHash()) {
                throw new IOException(path + " does not match its own state hash");
            }
        }
        return store;
    }

    /** The last four bytes of a snapshot are the CRC32C of everything before them. */
    private static void verifyChecksum(Path path) throws IOException {
        long body = Files.size(path) - Integer.BYTES;
        CRC32C crc = new CRC32C();
        try (DataInputStream in = new DataInputStream(
                new BufferedInputStream(Files.newInputStream(path), 1 << 16))) {
            byte[] chunk = new byte[1 << 16];
            for (long left = body; left > 0; ) {
                int n = in.read(chunk, 0, (int) Math.min(chunk.length, left));
                if (n < 0) {
                    break;
                }
                crc.update(chunk, 0, n);
                left -= n;
            }
            if (body < 0 || in.readInt() != (int) crc.getValue()) {
                throw new IOException(path + " is damaged");
            }
        }
    }
}
