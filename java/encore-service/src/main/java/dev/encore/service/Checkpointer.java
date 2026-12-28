package dev.encore.service;

import dev.encore.recommend.Engine;
import jakarta.annotation.PreDestroy;
import java.io.IOException;
import java.io.UncheckedIOException;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Component;

/** Saves a snapshot on a timer and at shutdown, so a restart replays little of the log. */
@Component
public class Checkpointer {

    private final Engine engine;

    public Checkpointer(Engine engine) {
        this.engine = engine;
    }

    @Scheduled(fixedDelayString = "${encore.checkpoint-millis}", initialDelayString = "${encore.checkpoint-millis}")
    public void onTimer() {
        checkpoint();
    }

    @PreDestroy
    public void onShutdown() {
        checkpoint();
    }

    private void checkpoint() {
        try {
            engine.checkpoint();
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }
}
