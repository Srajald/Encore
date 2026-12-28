package dev.encore.model;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;

class OnnxTasteEncoderTest {

    /**
     * user_encoder.onnx is a tiny model exported by the Python side. Each line of
     * encoder-expected.txt holds a history window and the taste vector PyTorch
     * produced for it, so this checks Java against Python across both runtimes.
     */
    @Test
    void givesTheVectorsPyTorchGave() throws Exception {
        Path model = Path.of(getClass().getResource("/user_encoder.onnx").toURI());
        List<String> lines = Files.readAllLines(Path.of(getClass().getResource("/encoder-expected.txt").toURI()));
        try (OnnxTasteEncoder encoder = new OnnxTasteEncoder(model)) {
            assertEquals(6, encoder.length());
            for (String line : lines) {
                String[] parts = line.trim().split(" ");
                long[] history = new long[encoder.length()];
                for (int i = 0; i < history.length; i++) {
                    history[i] = Long.parseLong(parts[i]);
                }
                float[] taste = encoder.encode(history);
                assertEquals(parts.length - history.length, taste.length);
                for (int d = 0; d < taste.length; d++) {
                    assertEquals(Float.parseFloat(parts[history.length + d]), taste[d], 1e-4f, line);
                }
            }
            assertEquals(16, lines.size());
        }
    }
}
