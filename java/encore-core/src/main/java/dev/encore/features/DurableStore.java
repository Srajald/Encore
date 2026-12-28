package dev.encore.features;

import dev.encore.event.Event;
import dev.encore.log.EventLog;
import dev.encore.time.Clock;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.stream.Stream;

/**
 * The feature store together with the files that let it survive a restart.
 *
 * <p>Every accepted event is appended to the log before it changes a feature.
 * A checkpoint forces the log to disk and writes a snapshot of the store.
 * Opening a directory loads the newest usable snapshot and replays the log
 * records that came after it, which gives back the state as of the last record
 * that reached the disk.
 */
public final class DurableStore implements AutoCloseable {

    private static final String SNAPSHOT_PREFIX = "snapshot-";
    private static final int SNAPSHOTS_KEPT = 2;

    private final Path snapshots;
    private final EventLog log;
    private final FeatureStore features;

    private DurableStore(Path snapshots, EventLog log, FeatureStore features) {
        this.snapshots = snapshots;
        this.log = log;
        this.features = features;
    }

    public static DurableStore open(Path dir, Clock clock, FeatureConfig config, ArtistMap artists,
                                    long segmentBytes) throws IOException {
        Path snapshots = dir.resolve("snapshots");
        Files.createDirectories(snapshots);
        EventLog log = EventLog.open(dir.resolve("log"), segmentBytes);

        FeatureStore features = null;
        List<Path> saved = list(snapshots);
        for (int i = saved.size() - 1; i >= 0 && features == null; i--) {
            try {
                FeatureStore candidate = FeatureStore.load(saved.get(i), clock, config, artists);
                if (candidate.applied() <= log.size()) {
                    features = candidate;
                }
            } catch (IOException damaged) {
                // fall back to an older snapshot, or to replaying the whole log
            }
        }
        if (features == null) {
            features = new FeatureStore(clock, config, artists);
        }
        log.replay(features.applied(), features::applyRecovered);
        return new DurableStore(snapshots, log, features);
    }

    public FeatureStore features() {
        return features;
    }

    public EventLog log() {
        return log;
    }

    /** Logs the event, then applies it. Returns the event's number in the log. */
    public long accept(Event event) throws IOException {
        features.check(event);
        long sequence = log.append(event);
        features.apply(event);
        return sequence;
    }

    /** Makes everything accepted so far durable and bounds how much log a restart must replay. */
    public void checkpoint() throws IOException {
        log.sync();
        features.save(snapshots.resolve(String.format("%s%020d.bin", SNAPSHOT_PREFIX, features.applied())));
        List<Path> saved = list(snapshots);
        for (int i = 0; i < saved.size() - SNAPSHOTS_KEPT; i++) {
            Files.delete(saved.get(i));
        }
    }

    @Override
    public void close() throws IOException {
        log.close();
    }

    /** Snapshot files, oldest first. */
    private static List<Path> list(Path snapshots) throws IOException {
        try (Stream<Path> files = Files.list(snapshots)) {
            return files.filter(p -> {
                String name = p.getFileName().toString();
                return name.startsWith(SNAPSHOT_PREFIX) && name.endsWith(".bin");
            }).sorted().toList();
        }
    }
}
