package dev.encore.service;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;

import dev.encore.features.ArtistMap;
import dev.encore.features.DurableStore;
import dev.encore.features.FeatureConfig;
import dev.encore.index.Dot;
import dev.encore.index.TrackVectors;
import dev.encore.log.EventLog;
import dev.encore.recommend.Catalogue;
import dev.encore.recommend.Engine;
import dev.encore.recommend.Retriever;
import dev.encore.recommend.TasteEncoder;
import dev.encore.service.RecommendationController.EventRequest;
import dev.encore.service.RecommendationController.RecommendationResponse;
import dev.encore.time.SimulatedClock;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Comparator;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;
import org.springframework.web.server.ResponseStatusException;

class RecommendationControllerTest {

    /** Three tracks (100, 101, 102) and a stand-in model that recommends the latest play first. */
    private static Engine engine(Path dir, SimulatedClock clock) throws IOException {
        TrackVectors tracks = new TrackVectors(new int[] {100, 101, 102},
                new float[] {1, 0, 0, 0, 1, 0, 0, 0, 1}, 3);
        TasteEncoder latestPlay = new TasteEncoder() {
            @Override
            public int length() {
                return 2;
            }

            @Override
            public float[] encode(long[] history) {
                float[] taste = new float[3];
                taste[(int) history[1] - 1] = 1;
                return taste;
            }
        };
        DurableStore store = DurableStore.open(dir, clock, FeatureConfig.standard(), ArtistMap.none(),
                EventLog.DEFAULT_SEGMENT_BYTES);
        return new Engine(store, Catalogue.of(tracks), latestPlay, Retriever.exact(tracks, Dot.SCALAR), 0);
    }

    @Test
    void anEventChangesTheNextRecommendation() throws IOException {
        Path dir = Files.createTempDirectory("encore-service-test");
        SimulatedClock clock = new SimulatedClock(1000);
        try (Engine engine = engine(dir, clock)) {
            RecommendationController controller = new RecommendationController(engine, clock);
            assertEquals(0, controller.recommend(7, 10).tracks().length);

            assertEquals(0, controller.event(new EventRequest(7, 101, null, null, null, null)).sequence());
            assertEquals(1000, controller.event(new EventRequest(7, 102, "like", null, null, null)).timestamp());
            RecommendationResponse response = controller.recommend(7, 2);
            assertArrayEquals(new int[] {101, 100}, response.tracks());
            assertEquals(7, response.listener());

            clock.advanceTo(1001);
            controller.event(new EventRequest(7, 102, "listen", 80, 200, false));
            assertArrayEquals(new int[] {102}, controller.recommend(7, 1).tracks());
            assertEquals(3, controller.health().eventsApplied());
            assertFalse(controller.health().ranker());

            assertThrows(ResponseStatusException.class,
                    () -> controller.event(new EventRequest(7, 102, "skip", null, null, null)));
        } finally {
            try (Stream<Path> files = Files.walk(dir)) {
                for (Path path : files.sorted(Comparator.reverseOrder()).toList()) {
                    Files.delete(path);
                }
            }
        }
    }
}
