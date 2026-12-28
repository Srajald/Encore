package dev.encore.rank;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import dev.encore.TestFiles;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Test;

class TreeRankerTest {

    /**
     * Two trees over features "a" and "b".
     * Tree 0: a at most 1.5 gives 10; otherwise b at most 0 gives 20, else 30.
     * Tree 1: a single leaf worth 0.5.
     */
    private static byte[] twoTrees() {
        ByteBuffer file = ByteBuffer.allocate(256).order(ByteOrder.LITTLE_ENDIAN);
        file.put("ENCRNK01".getBytes(StandardCharsets.US_ASCII)).putInt(2).putInt(2);
        file.putShort((short) 1).put((byte) 'a').putShort((short) 1).put((byte) 'b');
        file.putInt(2);
        file.putInt(0).putInt(1);                   // features tested
        file.putDouble(1.5).putDouble(0);           // thresholds
        file.putInt(~0).putInt(~1);                 // left children: leaves 0 and 1
        file.putInt(1).putInt(~2);                  // right children: node 1, leaf 2
        file.putDouble(10).putDouble(20).putDouble(30);
        file.putInt(0).putDouble(0.5);
        return Arrays.copyOf(file.array(), file.position());
    }

    private static double[] score(TreeRanker ranker, float... features) {
        int rows = features.length / ranker.features();
        double[] scores = new double[rows];
        ranker.score(features, rows, scores);
        return scores;
    }

    @Test
    void walksEachTreeAndAddsTheLeaves() throws IOException {
        Path dir = TestFiles.tempDir();
        try {
            Files.write(dir.resolve("ranker.bin"), twoTrees());
            TreeRanker ranker = TreeRanker.load(dir.resolve("ranker.bin"), new String[] {"a", "b"});
            assertEquals(2, ranker.trees());
            assertEquals(2, ranker.features());
            assertArrayEquals(new double[] {10.5, 10.5, 20.5, 20.5, 30.5, 10.5},
                    score(ranker,
                            1f, 99f,            // a below the threshold
                            1.5f, 99f,          // a equal to the threshold still goes left
                            2f, 0f,             // right, then b equal to its threshold goes left
                            2f, -3f,
                            2f, 0.001f,
                            Float.NaN, 5f));    // a missing value reads as zero, as in LightGBM
        } finally {
            TestFiles.delete(dir);
        }
    }

    @Test
    void reproducesLightGbmScoresExactly() throws IOException {
        // Both files come from python/tests/make_ranker_sample.py: a model trained by LightGBM, and the
        // scores LightGBM itself gave these rows, printed with every digit.
        TreeRanker ranker = TreeRanker.load(TestFiles.resource("ranker-sample.bin"));
        List<String> lines = Files.readAllLines(TestFiles.resource("ranker-expected.txt"));
        assertEquals(64, lines.size());
        for (String line : lines) {
            String[] parts = line.trim().split(" ");
            float[] features = new float[ranker.features()];
            for (int f = 0; f < features.length; f++) {
                features[f] = Float.parseFloat(parts[f]);
            }
            assertEquals(Double.parseDouble(parts[features.length]), score(ranker, features)[0]);
        }
    }

    @Test
    void refusesAModelTrainedOnOtherFeatures() throws IOException {
        Path dir = TestFiles.tempDir();
        try {
            Path path = dir.resolve("ranker.bin");
            Files.write(path, twoTrees());
            assertThrows(IOException.class, () -> TreeRanker.load(path, new String[] {"b", "a"}));
            assertThrows(IOException.class, () -> TreeRanker.load(path, new String[] {"a"}));
        } finally {
            TestFiles.delete(dir);
        }
    }

    @Test
    void refusesDamagedFiles() throws IOException {
        Path dir = TestFiles.tempDir();
        try {
            Path path = dir.resolve("ranker.bin");
            byte[] good = twoTrees();

            Files.write(path, Arrays.copyOf(good, good.length - 3));
            assertThrows(IOException.class, () -> TreeRanker.load(path));

            byte[] wrongMagic = good.clone();
            wrongMagic[0] = 'X';
            Files.write(path, wrongMagic);
            assertThrows(IOException.class, () -> TreeRanker.load(path));

            // Point node 1's right child back at node 0: a loop the scorer would never leave.
            byte[] loop = good.clone();
            int rightOfNodeOne = 8 + 8 + 6 + 4 + 8 + 16 + 8 + 4;
            ByteBuffer.wrap(loop).order(ByteOrder.LITTLE_ENDIAN).putInt(rightOfNodeOne, 0);
            Files.write(path, loop);
            assertThrows(IOException.class, () -> TreeRanker.load(path));
        } finally {
            TestFiles.delete(dir);
        }
    }
}
