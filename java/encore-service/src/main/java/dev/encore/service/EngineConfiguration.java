package dev.encore.service;

import ai.onnxruntime.OrtException;
import dev.encore.features.ArtistMap;
import dev.encore.features.DurableStore;
import dev.encore.features.FeatureConfig;
import dev.encore.index.Dot;
import dev.encore.index.HnswIndex;
import dev.encore.index.TrackVectors;
import dev.encore.log.EventLog;
import dev.encore.model.OnnxTasteEncoder;
import dev.encore.rank.CandidateFeatures;
import dev.encore.rank.TreeRanker;
import dev.encore.recommend.Catalogue;
import dev.encore.recommend.Engine;
import dev.encore.recommend.Retriever;
import dev.encore.time.Clock;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

/** Builds the engine from files on disk. Everything here is wiring; the logic lives in encore-core. */
@Configuration
public class EngineConfiguration {

    @Bean
    public Clock clock() {
        return Clock.system();
    }

    @Bean(destroyMethod = "close")
    public OnnxTasteEncoder encoder(@Value("${encore.artifacts}") String artifacts) throws OrtException {
        return new OnnxTasteEncoder(Path.of(artifacts, "user_encoder.onnx"));
    }

    @Bean(destroyMethod = "close")
    public Engine engine(Clock clock, OnnxTasteEncoder encoder,
                         @Value("${encore.artifacts}") String artifacts,
                         @Value("${encore.state}") String state,
                         @Value("${encore.artists}") String artists,
                         @Value("${encore.ef}") int ef,
                         @Value("${encore.skip-recent}") int skipRecent,
                         @Value("${encore.ranker}") String rankerPath,
                         @Value("${encore.candidates}") int candidates) throws IOException {
        Dot dot = dot();
        TrackVectors tracks = TrackVectors.load(Path.of(artifacts, "track_vectors.bin"));
        Path saved = Path.of(artifacts, "hnsw.bin");
        HnswIndex index;
        if (Files.exists(saved)) {
            index = HnswIndex.load(saved, dot);
        } else {
            index = HnswIndex.build(tracks, 16, 200, 42, dot);
            index.save(saved);
        }
        ArtistMap artistMap = artists.isBlank() ? ArtistMap.none() : ArtistMap.load(Path.of(artists));
        DurableStore store = DurableStore.open(Path.of(state), clock, FeatureConfig.standard(), artistMap,
                EventLog.DEFAULT_SEGMENT_BYTES);
        if (rankerPath.isBlank()) {
            return new Engine(store, Catalogue.of(tracks), encoder, Retriever.hnsw(index, ef), skipRecent);
        }
        // The ranker can only re-order what retrieval finds, so the index must search wide enough
        // to return that many good candidates.
        TreeRanker ranker = TreeRanker.load(Path.of(rankerPath),
                new CandidateFeatures(store.features().config()).names());
        return new Engine(store, Catalogue.of(tracks), encoder,
                Retriever.hnsw(index, Math.max(ef, 2 * candidates)), skipRecent, ranker, candidates);
    }

    /** The Vector API dot product when the JVM was started with --add-modules jdk.incubator.vector. */
    private static Dot dot() {
        try {
            return (Dot) Class.forName("dev.encore.simd.VectorApiDot").getDeclaredConstructor().newInstance();
        } catch (ReflectiveOperationException | LinkageError e) {
            return Dot.SCALAR;
        }
    }
}
