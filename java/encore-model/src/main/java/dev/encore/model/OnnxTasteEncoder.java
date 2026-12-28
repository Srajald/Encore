package dev.encore.model;

import ai.onnxruntime.NodeInfo;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;
import dev.encore.recommend.TasteEncoder;
import java.nio.LongBuffer;
import java.nio.file.Path;
import java.util.Map;

/**
 * The trained user encoder (docs/model-files.md), run through ONNX Runtime.
 * One instance serves any number of threads.
 */
public final class OnnxTasteEncoder implements TasteEncoder, AutoCloseable {

    private static final String INPUT = "history";

    private final OrtEnvironment environment = OrtEnvironment.getEnvironment();
    private final OrtSession session;
    private final int length;

    public OnnxTasteEncoder(Path model) throws OrtException {
        try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
            // One thread per request keeps latency predictable when many requests run at once.
            options.setIntraOpNumThreads(1);
            session = environment.createSession(model.toString(), options);
        }
        NodeInfo input = session.getInputInfo().get(INPUT);
        length = (int) ((TensorInfo) input.getInfo()).getShape()[1];
    }

    @Override
    public int length() {
        return length;
    }

    @Override
    public float[] encode(long[] history) {
        try (OnnxTensor tensor = OnnxTensor.createTensor(environment, LongBuffer.wrap(history), new long[] {1, length});
             OrtSession.Result result = session.run(Map.of(INPUT, tensor))) {
            return ((float[][]) result.get(0).getValue())[0];
        } catch (OrtException e) {
            throw new IllegalStateException("the user encoder failed", e);
        }
    }

    @Override
    public void close() throws OrtException {
        session.close();
    }
}
