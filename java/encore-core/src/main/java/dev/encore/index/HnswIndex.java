package dev.encore.index;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;
import java.util.function.IntPredicate;

/**
 * Approximate nearest-neighbour index (HNSW, Malkov and Yashunin 2018) for
 * maximum dot product, written on primitive arrays.
 *
 * <p>Every vector is a node in a layered graph. Layer 0 holds all nodes; each
 * higher layer holds a geometrically smaller sample. A search walks greedily
 * down the upper layers to find a good starting node, then explores layer 0
 * while keeping the best {@code ef} nodes seen.
 *
 * <p>Builds are deterministic: a node's layer comes from a hash of the seed and
 * its row, and ties between equal scores are broken by row. The same vectors
 * added in the same order always give the same graph.
 *
 * <p>Threading: searches may run concurrently with each other. {@link #add}
 * must not run concurrently with anything; the caller serialises it.
 */
public final class HnswIndex {

    private static final byte[] MAGIC = "ENCHNSW1".getBytes(StandardCharsets.US_ASCII);
    private static final int HEADER_BYTES = MAGIC.length + 6 * Integer.BYTES + Long.BYTES;

    private final int dim;
    private final int m;              // links per node on layers above 0
    private final int m0;             // links per node on layer 0
    private final int efConstruction;
    private final long seed;
    private final Dot dot;
    private final double levelScale;

    private float[] vectors;
    private int[] trackIds;
    private int[] links0;             // per row: link count, then m0 slots
    private int[][] upper;            // per row above layer 0: per layer, link count then m slots
    private int size;
    private int entry = -1;
    private int maxLevel = -1;

    private final ThreadLocal<Scratch> scratch = ThreadLocal.withInitial(Scratch::new);

    public HnswIndex(int dim, int m, int efConstruction, long seed, Dot dot) {
        this.dim = dim;
        this.m = m;
        this.m0 = 2 * m;
        this.efConstruction = efConstruction;
        this.seed = seed;
        this.dot = dot;
        this.levelScale = 1.0 / Math.log(m);
        reserve(1024);
    }

    public static HnswIndex build(TrackVectors tracks, int m, int efConstruction, long seed, Dot dot) {
        HnswIndex index = new HnswIndex(tracks.dim(), m, efConstruction, seed, dot);
        index.reserve(tracks.count());
        float[] vector = new float[tracks.dim()];
        for (int row = 0; row < tracks.count(); row++) {
            System.arraycopy(tracks.data(), row * tracks.dim(), vector, 0, tracks.dim());
            index.add(tracks.ids()[row], vector);
        }
        return index;
    }

    public int size() {
        return size;
    }

    public int dim() {
        return dim;
    }

    public int trackId(int row) {
        return trackIds[row];
    }

    /** Adds a vector and returns its row. Rows are assigned in order, starting at 0. */
    public int add(int trackId, float[] vector) {
        if (vector.length != dim) {
            throw new IllegalArgumentException("expected " + dim + " values, got " + vector.length);
        }
        int row = size;
        reserve(row + 1);
        System.arraycopy(vector, 0, vectors, row * dim, dim);
        trackIds[row] = trackId;
        int level = levelOf(row);
        if (level > 0) {
            upper[row] = new int[level * (m + 1)];
        }
        size = row + 1;
        if (entry < 0) {
            entry = row;
            maxLevel = level;
            return row;
        }

        Scratch s = scratch.get();
        int offset = row * dim;
        int start = entry;
        for (int layer = maxLevel; layer > level; layer--) {
            start = greedy(vectors, offset, start, layer);
        }
        for (int layer = Math.min(level, maxLevel); layer >= 0; layer--) {
            searchLayer(vectors, offset, start, efConstruction, layer, null, s);
            start = s.rows[0];
            int[] links = linksOf(row, layer);
            int base = baseOf(row, layer);
            int chosen = select(s.rows, s.scores, s.count, m, links, base + 1, s);
            links[base] = chosen;
            for (int i = 1; i <= chosen; i++) {
                link(links[base + i], row, layer, s);
            }
        }
        if (level > maxLevel) {
            maxLevel = level;
            entry = row;
        }
        return row;
    }

    /**
     * The k rows with the highest dot product against the query, best first.
     * A larger ef explores more of the graph: better recall, slower search.
     * Rows rejected by the filter are still walked through but never returned;
     * a null filter allows every row.
     */
    public Hits search(float[] query, int k, int ef, IntPredicate allowed) {
        if (query.length != dim) {
            throw new IllegalArgumentException("expected " + dim + " values, got " + query.length);
        }
        if (size == 0) {
            return new Hits(new int[0], new float[0]);
        }
        Scratch s = scratch.get();
        int start = entry;
        for (int layer = maxLevel; layer > 0; layer--) {
            start = greedy(query, 0, start, layer);
        }
        searchLayer(query, 0, start, Math.max(ef, k), 0, allowed, s);
        int n = Math.min(k, s.count);
        return new Hits(Arrays.copyOf(s.rows, n), Arrays.copyOf(s.scores, n));
    }

    /** Layer for a row: 0 for most rows, each higher layer m times rarer. */
    private int levelOf(int row) {
        long z = seed + (row + 1) * 0x9E3779B97F4A7C15L;
        z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
        z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
        z ^= z >>> 31;
        double uniform = ((z >>> 11) + 1) * 0x1.0p-53;
        return (int) (-Math.log(uniform) * levelScale);
    }

    private int[] linksOf(int row, int layer) {
        return layer == 0 ? links0 : upper[row];
    }

    private int baseOf(int row, int layer) {
        return layer == 0 ? row * (m0 + 1) : (layer - 1) * (m + 1);
    }

    private float score(float[] query, int offset, int row) {
        return dot.dot(query, offset, vectors, row * dim, dim);
    }

    /** Moves to a better neighbour until none is better. */
    private int greedy(float[] query, int offset, int start, int layer) {
        int best = start;
        float bestScore = score(query, offset, best);
        boolean moved = true;
        while (moved) {
            moved = false;
            int[] links = linksOf(best, layer);
            int base = baseOf(best, layer);
            for (int i = 1, n = links[base]; i <= n; i++) {
                int row = links[base + i];
                float s = score(query, offset, row);
                if (ScoreHeap.better(s, row, bestScore, best)) {
                    best = row;
                    bestScore = s;
                    moved = true;
                }
            }
        }
        return best;
    }

    /** Best-first exploration of one layer. Leaves up to ef rows in s.rows, best first. */
    private void searchLayer(float[] query, int offset, int start, int ef, int layer,
                             IntPredicate allowed, Scratch s) {
        s.begin(size);
        ScoreHeap frontier = s.frontier;
        ScoreHeap results = s.results;
        frontier.clear();
        results.clear();

        float startScore = score(query, offset, start);
        s.visited[start] = s.epoch;
        frontier.push(startScore, start);
        if (allowed == null || allowed.test(start)) {
            results.push(startScore, start);
        }
        while (!frontier.isEmpty()) {
            int current = frontier.topRow();
            float currentScore = frontier.topScore();
            if (results.size() >= ef
                    && ScoreHeap.better(results.topScore(), results.topRow(), currentScore, current)) {
                break;
            }
            frontier.pop();
            int[] links = linksOf(current, layer);
            int base = baseOf(current, layer);
            for (int i = 1, n = links[base]; i <= n; i++) {
                int row = links[base + i];
                if (s.visited[row] == s.epoch) {
                    continue;
                }
                s.visited[row] = s.epoch;
                float rowScore = score(query, offset, row);
                if (results.size() < ef
                        || ScoreHeap.better(rowScore, row, results.topScore(), results.topRow())) {
                    frontier.push(rowScore, row);
                    if (allowed == null || allowed.test(row)) {
                        results.push(rowScore, row);
                        if (results.size() > ef) {
                            results.pop();
                        }
                    }
                }
            }
        }

        s.count = results.size();
        s.ensureOutput(s.count);
        for (int i = s.count - 1; i >= 0; i--) {
            s.rows[i] = results.topRow();
            s.scores[i] = results.topScore();
            results.pop();
        }
    }

    /**
     * Picks up to max links from candidates sorted best first. A candidate is
     * skipped when it is more similar to an already chosen link than to the
     * node itself, which spreads links across directions instead of clustering them.
     */
    private int select(int[] rows, float[] scores, int count, int max, int[] out, int outStart, Scratch s) {
        int chosen = 0;
        for (int i = 0; i < count && chosen < max; i++) {
            int candidate = rows[i];
            boolean keep = true;
            for (int j = 0; j < chosen; j++) {
                float toChosen = dot.dot(vectors, candidate * dim, vectors, s.picked[j] * dim, dim);
                if (toChosen > scores[i]) {
                    keep = false;
                    break;
                }
            }
            if (keep) {
                s.picked[chosen++] = candidate;
            }
        }
        System.arraycopy(s.picked, 0, out, outStart, chosen);
        return chosen;
    }

    /** Adds a link from one node to another, re-selecting the node's links if it is full. */
    private void link(int from, int to, int layer, Scratch s) {
        int[] links = linksOf(from, layer);
        int base = baseOf(from, layer);
        int capacity = layer == 0 ? m0 : m;
        int count = links[base];
        if (count < capacity) {
            links[base + 1 + count] = to;
            links[base] = count + 1;
            return;
        }
        // Insertion sort of the existing links plus the new one, best first.
        int total = 0;
        for (int i = 0; i <= count; i++) {
            int row = i < count ? links[base + 1 + i] : to;
            float rowScore = dot.dot(vectors, from * dim, vectors, row * dim, dim);
            int at = total++;
            while (at > 0 && ScoreHeap.better(rowScore, row, s.sortScores[at - 1], s.sortRows[at - 1])) {
                s.sortRows[at] = s.sortRows[at - 1];
                s.sortScores[at] = s.sortScores[at - 1];
                at--;
            }
            s.sortRows[at] = row;
            s.sortScores[at] = rowScore;
        }
        links[base] = select(s.sortRows, s.sortScores, total, capacity, links, base + 1, s);
    }

    private void reserve(int rows) {
        int capacity = trackIds == null ? 0 : trackIds.length;
        if (rows <= capacity) {
            return;
        }
        int grown = Math.max(rows, capacity + (capacity >> 1));
        vectors = vectors == null ? new float[grown * dim] : Arrays.copyOf(vectors, grown * dim);
        trackIds = trackIds == null ? new int[grown] : Arrays.copyOf(trackIds, grown);
        links0 = links0 == null ? new int[grown * (m0 + 1)] : Arrays.copyOf(links0, grown * (m0 + 1));
        upper = upper == null ? new int[grown][] : Arrays.copyOf(upper, grown);
    }

    /**
     * File layout, little-endian: magic, dim, m, efConstruction, size, entry row,
     * top layer, seed, then track ids, vectors, layer-0 links, each row's layer,
     * and the upper-layer links of all rows back to back.
     */
    public void save(Path path) throws IOException {
        int[] levels = new int[size];
        int upperInts = 0;
        for (int row = 0; row < size; row++) {
            levels[row] = upper[row] == null ? 0 : upper[row].length / (m + 1);
            upperInts += levels[row] * (m + 1);
        }
        int[] upperFlat = new int[upperInts];
        for (int row = 0, at = 0; row < size; row++) {
            if (upper[row] != null) {
                System.arraycopy(upper[row], 0, upperFlat, at, upper[row].length);
                at += upper[row].length;
            }
        }
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.CREATE,
                StandardOpenOption.WRITE, StandardOpenOption.TRUNCATE_EXISTING)) {
            ByteBuffer header = ByteBuffer.allocate(HEADER_BYTES).order(ByteOrder.LITTLE_ENDIAN);
            header.put(MAGIC).putInt(dim).putInt(m).putInt(efConstruction).putInt(size)
                    .putInt(entry).putInt(maxLevel).putLong(seed).flip();
            while (header.hasRemaining()) {
                channel.write(header);
            }
            ByteBuffer chunk = ByteBuffer.allocate(1 << 16).order(ByteOrder.LITTLE_ENDIAN);
            writeInts(channel, chunk, trackIds, size);
            writeFloats(channel, chunk, vectors, size * dim);
            writeInts(channel, chunk, links0, size * (m0 + 1));
            writeInts(channel, chunk, levels, size);
            writeInts(channel, chunk, upperFlat, upperInts);
        }
    }

    public static HnswIndex load(Path path, Dot dot) throws IOException {
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.READ)) {
            ByteBuffer file = channel.map(FileChannel.MapMode.READ_ONLY, 0, channel.size())
                    .order(ByteOrder.LITTLE_ENDIAN);
            byte[] magic = new byte[MAGIC.length];
            file.get(magic);
            if (!Arrays.equals(magic, MAGIC)) {
                throw new IOException(path + " is not an Encore index file");
            }
            int dim = file.getInt();
            int m = file.getInt();
            int efConstruction = file.getInt();
            int size = file.getInt();
            int entry = file.getInt();
            int maxLevel = file.getInt();
            long seed = file.getLong();

            HnswIndex index = new HnswIndex(dim, m, efConstruction, seed, dot);
            index.trackIds = readInts(file, size);
            index.vectors = new float[size * dim];
            file.asFloatBuffer().get(index.vectors);
            file.position(file.position() + Float.BYTES * size * dim);
            index.links0 = readInts(file, size * (index.m0 + 1));
            int[] levels = readInts(file, size);
            index.upper = new int[size][];
            for (int row = 0; row < size; row++) {
                if (levels[row] > 0) {
                    index.upper[row] = readInts(file, levels[row] * (m + 1));
                }
            }
            index.size = size;
            index.entry = entry;
            index.maxLevel = maxLevel;
            return index;
        }
    }

    private static void writeInts(FileChannel channel, ByteBuffer chunk, int[] values, int count)
            throws IOException {
        for (int done = 0; done < count; ) {
            int n = Math.min(count - done, chunk.capacity() / Integer.BYTES);
            chunk.clear();
            chunk.asIntBuffer().put(values, done, n);
            chunk.limit(n * Integer.BYTES);
            while (chunk.hasRemaining()) {
                channel.write(chunk);
            }
            done += n;
        }
    }

    private static void writeFloats(FileChannel channel, ByteBuffer chunk, float[] values, int count)
            throws IOException {
        for (int done = 0; done < count; ) {
            int n = Math.min(count - done, chunk.capacity() / Float.BYTES);
            chunk.clear();
            chunk.asFloatBuffer().put(values, done, n);
            chunk.limit(n * Float.BYTES);
            while (chunk.hasRemaining()) {
                channel.write(chunk);
            }
            done += n;
        }
    }

    private static int[] readInts(ByteBuffer file, int count) {
        int[] values = new int[count];
        file.asIntBuffer().get(values);
        file.position(file.position() + Integer.BYTES * count);
        return values;
    }

    /** Per-thread working memory, reused across searches. */
    private final class Scratch {
        int[] visited = new int[0];
        int epoch;
        final ScoreHeap frontier = new ScoreHeap(true, 256);
        final ScoreHeap results = new ScoreHeap(false, 256);
        int[] rows = new int[256];
        float[] scores = new float[256];
        int count;
        final int[] picked = new int[m0 + 1];
        final int[] sortRows = new int[m0 + 1];
        final float[] sortScores = new float[m0 + 1];

        void begin(int size) {
            if (visited.length < size) {
                visited = new int[Math.max(size, visited.length + (visited.length >> 1))];
                epoch = 0;
            }
            if (++epoch == 0) {
                Arrays.fill(visited, 0);
                epoch = 1;
            }
        }

        void ensureOutput(int n) {
            if (rows.length < n) {
                rows = new int[n];
                scores = new float[n];
            }
        }
    }
}
