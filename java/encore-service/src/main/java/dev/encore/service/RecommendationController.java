package dev.encore.service;

import dev.encore.event.Event;
import dev.encore.recommend.Engine;
import dev.encore.recommend.Recommendation;
import dev.encore.time.Clock;
import java.io.IOException;
import java.util.Map;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.server.ResponseStatusException;

@RestController
public class RecommendationController {

    /** Only listener and track are required. A listen with no playedRatio counts as played in full. */
    public record EventRequest(int listener, int track, String type, Integer playedRatio, Integer trackLength,
                               Boolean organic) {
    }

    public record EventResponse(long sequence, long timestamp) {
    }

    public record RecommendationResponse(int listener, int[] tracks, float[] scores, long micros) {
    }

    /** @param ranker whether a ranker re-orders the retrieved tracks */
    public record Health(String status, long eventsApplied, boolean ranker) {
    }

    private static final int MAX_K = 100;
    private static final Map<String, Integer> TYPES = Map.of("listen", Event.LISTEN, "like", Event.LIKE,
            "dislike", Event.DISLIKE, "unlike", Event.UNLIKE, "undislike", Event.UNDISLIKE);

    private final Engine engine;
    private final Clock clock;
    private final Object stamping = new Object();

    public RecommendationController(Engine engine, Clock clock) {
        this.engine = engine;
        this.clock = clock;
    }

    @GetMapping("/recommendations")
    public RecommendationResponse recommend(@RequestParam("listener") int listener,
                                            @RequestParam(name = "k", defaultValue = "10") int k) {
        long started = System.nanoTime();
        Recommendation recommendation = engine.recommend(listener, Math.max(1, Math.min(k, MAX_K)));
        return new RecommendationResponse(listener, recommendation.tracks(), recommendation.scores(),
                (System.nanoTime() - started) / 1000);
    }

    @PostMapping("/events")
    public EventResponse event(@RequestBody EventRequest request) throws IOException {
        Integer type = TYPES.get(request.type() == null ? "listen" : request.type());
        if (type == null) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "unknown event type " + request.type());
        }
        int ratio = request.playedRatio() != null ? request.playedRatio() : type == Event.LISTEN ? 100 : 0;
        // The server stamps the time. Stamping and accepting under one lock keeps events in time order.
        synchronized (stamping) {
            int now = (int) clock.now();
            Event event = new Event(now, request.listener(), request.track(),
                    request.trackLength() != null ? request.trackLength() : 0, ratio, type,
                    request.organic() == null || request.organic());
            return new EventResponse(engine.accept(event), now);
        }
    }

    @GetMapping("/health")
    public Health health() {
        return new Health("ok", engine.applied(), engine.ranked());
    }
}
