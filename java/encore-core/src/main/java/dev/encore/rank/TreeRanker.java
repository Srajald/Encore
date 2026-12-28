package dev.encore.rank;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

/**
 * Scores candidates with the gradient-boosted trees trained in Python, read
 * from the file the Python exporter writes (docs/ranker-file.md).
 *
 * <p>All trees share four flat arrays. A candidate walks each tree from its
 * root, going left when the feature is at most the threshold, and the score is
 * the sum of the leaves it lands on, added in tree order. Those are the same
 * steps LightGBM takes, in the same double arithmetic, so the scores match its
 * own to the last bit.
 *
 * <p>Safe to share between threads once loaded.
 */
public final class TreeRanker implements Ranker {

    private static final byte[] MAGIC = "ENCRNK01".getBytes(StandardCharsets.US_ASCII);

    private final String[] names;
    private final int[] root;          // per tree: its first node, or ~leaf for a tree that is a single leaf
    private final int[] feature;       // per node: which feature it tests
    private final double[] threshold;  // per node: go left when the feature is at most this
    private final int[] left;          // per node: next node, or ~leaf
    private final int[] right;
    private final double[] leaf;

    private TreeRanker(String[] names, int[] root, int[] feature, double[] threshold, int[] left, int[] right,
                       double[] leaf) {
        this.names = names;
        this.root = root;
        this.feature = feature;
        this.threshold = threshold;
        this.left = left;
        this.right = right;
        this.leaf = leaf;
    }

    /**
     * @param expected the feature names the caller will supply, in order; the file must have been
     *                 trained on exactly these, or loading fails
     */
    public static TreeRanker load(Path path, String[] expected) throws IOException {
        TreeRanker ranker = load(path);
        if (!Arrays.equals(ranker.names, expected)) {
            throw new IOException(path + " was trained on features " + Arrays.toString(ranker.names)
                    + " but the service computes " + Arrays.toString(expected));
        }
        return ranker;
    }

    public static TreeRanker load(Path path) throws IOException {
        ByteBuffer file = ByteBuffer.wrap(Files.readAllBytes(path)).order(ByteOrder.LITTLE_ENDIAN);
        try {
            byte[] magic = new byte[MAGIC.length];
            file.get(magic);
            if (!Arrays.equals(magic, MAGIC)) {
                throw new IOException(path + " is not an Encore ranker file");
            }
            int featureCount = file.getInt();
            int treeCount = file.getInt();
            String[] names = new String[featureCount];
            for (int f = 0; f < featureCount; f++) {
                byte[] name = new byte[file.getShort() & 0xFFFF];
                file.get(name);
                names[f] = new String(name, StandardCharsets.UTF_8);
            }

            // First pass sizes the arrays, second pass fills them.
            int start = file.position();
            int nodes = 0;
            int leaves = 0;
            for (int t = 0; t < treeCount; t++) {
                int n = file.getInt();
                file.position(file.position() + n * (3 * Integer.BYTES + Double.BYTES) + (n + 1) * Double.BYTES);
                nodes += n;
                leaves += n + 1;
            }
            if (file.hasRemaining()) {
                throw new IOException(path + " has bytes left over after its last tree");
            }
            file.position(start);

            int[] root = new int[treeCount];
            int[] feature = new int[nodes];
            double[] threshold = new double[nodes];
            int[] left = new int[nodes];
            int[] right = new int[nodes];
            double[] leaf = new double[leaves];
            int nodeBase = 0;
            int leafBase = 0;
            for (int t = 0; t < treeCount; t++) {
                int n = file.getInt();
                root[t] = n == 0 ? ~leafBase : nodeBase;
                for (int i = 0; i < n; i++) {
                    feature[nodeBase + i] = file.getInt();
                    if (feature[nodeBase + i] < 0 || feature[nodeBase + i] >= featureCount) {
                        throw new IOException(path + " tests a feature that does not exist");
                    }
                }
                for (int i = 0; i < n; i++) {
                    threshold[nodeBase + i] = file.getDouble();
                }
                for (int i = 0; i < n; i++) {
                    left[nodeBase + i] = child(file.getInt(), i, n, nodeBase, leafBase, path);
                }
                for (int i = 0; i < n; i++) {
                    right[nodeBase + i] = child(file.getInt(), i, n, nodeBase, leafBase, path);
                }
                for (int i = 0; i <= n; i++) {
                    leaf[leafBase + i] = file.getDouble();
                }
                nodeBase += n;
                leafBase += n + 1;
            }
            return new TreeRanker(names, root, feature, threshold, left, right, leaf);
        } catch (RuntimeException truncated) {
            throw new IOException(path + " is damaged", truncated);
        }
    }

    /**
     * Turns a child reference inside one tree into a position in the shared
     * arrays. A node's children always come after it, which rules out loops.
     */
    private static int child(int reference, int node, int nodes, int nodeBase, int leafBase, Path path)
            throws IOException {
        if (reference >= 0) {
            if (reference <= node || reference >= nodes) {
                throw new IOException(path + " has a tree whose nodes are out of order");
            }
            return nodeBase + reference;
        }
        if (~reference > nodes) {
            throw new IOException(path + " points at a leaf that does not exist");
        }
        return ~(leafBase + ~reference);
    }

    @Override
    public int features() {
        return names.length;
    }

    public String[] names() {
        return names.clone();
    }

    public int trees() {
        return root.length;
    }

    @Override
    public void score(float[] features, int rows, double[] scores) {
        int width = names.length;
        Arrays.fill(scores, 0, rows, 0.0);
        // One tree at a time over all the candidates, not one candidate over all the trees: a tree's
        // nodes then stay in the fastest cache while every candidate walks it. Each candidate's leaves
        // are still added in tree order, so the sum is the same to the last bit.
        for (int start : root) {
            for (int row = 0; row < rows; row++) {
                int base = row * width;
                int at = start;
                while (at >= 0) {
                    double value = features[base + feature[at]];
                    if (value != value) {
                        value = 0;   // LightGBM reads a missing value as zero in trees trained without any
                    }
                    at = value <= threshold[at] ? left[at] : right[at];
                }
                scores[row] += leaf[~at];
            }
        }
    }
}
