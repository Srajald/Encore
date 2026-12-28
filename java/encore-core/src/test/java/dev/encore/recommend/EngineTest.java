package dev.encore.recommend;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import dev.encore.TestFiles;
import dev.encore.event.Event;
import dev.encore.time.SimulatedClock;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import jdk.jfr.Recording;
import jdk.jfr.consumer.RecordedEvent;
import jdk.jfr.consumer.RecordingFile;
import org.junit.jupiter.api.Test;

class EngineTest {

    private static void play(Engine engine, SimulatedClock clock, int ts, int uid, int track) throws IOException {
        clock.advanceTo(ts);
        engine.accept(Event.listen(ts, uid, track, 100));
    }

    @Test
    void recommendsFromTheListenersLatestPlays() throws IOException {
        Path dir = TestFiles.tempDir();
        SimulatedClock clock = new SimulatedClock(0);
        try (Engine engine = TestWorld.engine(dir, clock, 0)) {
            play(engine, clock, 10, 1, 100);
            play(engine, clock, 20, 1, 101);
            play(engine, clock, 30, 1, 102);
            play(engine, clock, 40, 2, 110);
            assertArrayEquals(new int[] {102, 101, 100, 103}, engine.recommend(1, 4).tracks());
            assertArrayEquals(new float[] {3, 2, 1, 0}, engine.recommend(1, 4).scores());

            play(engine, clock, 50, 1, 105);   // the window holds three plays, so 100 drops out
            assertArrayEquals(new int[] {105, 102, 101, 100}, engine.recommend(1, 4).tracks());
            assertArrayEquals(new int[] {110, 100}, engine.recommend(2, 2).tracks());
            assertEquals(5, engine.applied());
        } finally {
            TestFiles.delete(dir);
        }
    }

    @Test
    void tracksTheModelHasNeverSeenAreLeftOutOfTheHistory() throws IOException {
        Path dir = TestFiles.tempDir();
        SimulatedClock clock = new SimulatedClock(0);
        try (Engine engine = TestWorld.engine(dir, clock, 0)) {
            play(engine, clock, 10, 1, 100);
            play(engine, clock, 20, 1, 999);
            play(engine, clock, 30, 1, 101);
            play(engine, clock, 40, 2, 999);
            assertArrayEquals(new int[] {101, 100}, engine.recommend(1, 2).tracks());
            assertEquals(0, engine.recommend(2, 5).tracks().length);   // nothing usable in the history
            assertEquals(0, engine.recommend(3, 5).tracks().length);   // a listener never seen
        } finally {
            TestFiles.delete(dir);
        }
    }

    @Test
    void aRankerReordersTheCandidatesAndNothingElse() throws IOException {
        Path dir = TestFiles.tempDir();
        SimulatedClock clock = new SimulatedClock(0);
        // The stand-in ranker prefers whichever candidate has been played most, by anyone.
        try (Engine engine = TestWorld.engine(dir, clock, 0, TestWorld.rankBy("track_plays"), 5)) {
            play(engine, clock, 10, 1, 100);
            play(engine, clock, 20, 1, 101);
            play(engine, clock, 30, 1, 102);
            play(engine, clock, 40, 2, 101);
            play(engine, clock, 50, 2, 101);
            for (int ts = 60; ts < 100; ts += 10) {
                play(engine, clock, ts, 2, 110);   // the most played track, but not among listener 1's candidates
            }

            // Retrieval gives 102, 101, 100, 103, 104. Track 101 has three plays; 102 and 100 have one
            // each and keep their retrieval order, as do the unplayed 103 and 104.
            Recommendation top = engine.recommend(1, 5);
            assertArrayEquals(new int[] {101, 102, 100, 103, 104}, top.tracks());
            assertArrayEquals(new float[] {3, 1, 1, 0, 0}, top.scores());
            assertArrayEquals(new int[] {101, 102}, engine.recommend(1, 2).tracks());
            // Asking for more than the usual number of candidates widens retrieval to match.
            assertEquals(7, engine.recommend(1, 7).tracks().length);
            assertEquals(0, engine.recommend(3, 5).tracks().length);
        } finally {
            TestFiles.delete(dir);
        }
    }

    @Test
    void candidatesCarryTheFeaturesTheRankerReads() throws IOException {
        Path dir = TestFiles.tempDir();
        SimulatedClock clock = new SimulatedClock(0);
        try (Engine engine = TestWorld.engine(dir, clock, 0)) {
            play(engine, clock, 10, 1, 100);
            play(engine, clock, 20, 1, 101);
            play(engine, clock, 30, 2, 101);
            clock.advanceTo(50);

            Candidates found = engine.candidates(1, 3);
            int width = engine.featureNames().length;
            assertArrayEquals(new int[] {101, 100, 102}, found.tracks());
            assertEquals(width, found.width());
            assertEquals(3 * width, found.features().length);
            float[] second = Arrays.copyOfRange(found.features(), width, 2 * width);
            assertEquals(2f, second[TestWorld.feature("retrieval_score")]);
            assertEquals(1f, second[TestWorld.feature("retrieval_rank")]);
            assertEquals(1f, second[TestWorld.feature("retrieval_score_gap")]);
            assertEquals(2f, second[TestWorld.feature("listener_plays")]);
            assertEquals(30f, second[TestWorld.feature("listener_idle_seconds")]);
            assertEquals(40f, second[TestWorld.feature("track_last_played_seconds")]);
            assertEquals(2f, found.features()[TestWorld.feature("track_plays")]);   // 101, played by both listeners
            assertEquals(0, engine.candidates(9, 3).size());
        } finally {
            TestFiles.delete(dir);
        }
    }

    @Test
    void eachRequestIsAFlightRecorderEventWithItsStageTimes() throws IOException {
        Path dir = TestFiles.tempDir();
        SimulatedClock clock = new SimulatedClock(0);
        try (Engine engine = TestWorld.engine(dir.resolve("state"), clock, 0, TestWorld.rankBy("track_plays"), 5);
             Recording recording = new Recording()) {
            play(engine, clock, 10, 1, 100);
            play(engine, clock, 20, 1, 101);
            engine.recommend(1, 3);   // before the recording starts: must not appear

            recording.enable("encore.Recommend");
            recording.start();
            engine.recommend(1, 3);
            engine.recommend(9, 3);   // an unknown listener still gets an event, with nothing returned
            recording.stop();
            recording.dump(dir.resolve("requests.jfr"));

            List<RecordedEvent> requests = RecordingFile.readAllEvents(dir.resolve("requests.jfr")).stream()
                    .filter(event -> event.getEventType().getName().equals("encore.Recommend")).toList();
            assertEquals(2, requests.size());
            RecordedEvent first = requests.get(0);
            assertEquals(5, first.getInt("candidates"));
            assertEquals(3, first.getInt("returned"));
            long stages = 0;
            for (String stage : List.of("historyNanos", "encodeNanos", "retrieveNanos", "featureNanos", "rankNanos")) {
                assertTrue(first.getLong(stage) >= 0);
                stages += first.getLong(stage);
            }
            assertTrue(stages > 0);
            assertEquals(0, requests.get(1).getInt("returned"));
        } finally {
            TestFiles.delete(dir);
        }
    }

    @Test
    void theLatestPlaysCanBeHeldBack() throws IOException {
        Path dir = TestFiles.tempDir();
        SimulatedClock clock = new SimulatedClock(0);
        try (Engine engine = TestWorld.engine(dir, clock, 2)) {
            play(engine, clock, 10, 1, 100);
            play(engine, clock, 20, 1, 101);
            play(engine, clock, 30, 1, 102);
            assertArrayEquals(new int[] {100, 103, 104}, engine.recommend(1, 3).tracks());
        } finally {
            TestFiles.delete(dir);
        }
    }
}
