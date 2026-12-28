package dev.encore.recommend;

import jdk.jfr.Category;
import jdk.jfr.Description;
import jdk.jfr.Event;
import jdk.jfr.Label;
import jdk.jfr.Name;
import jdk.jfr.StackTrace;
import jdk.jfr.Timespan;

/**
 * One recommendation request, as a JDK Flight Recorder event: how long it took
 * and how that time divides between the stages. Nothing is recorded, and next
 * to nothing is spent, unless a recording has switched the event on. Read it
 * with {@code jfr print --events encore.Recommend recording.jfr}.
 */
@Name("encore.Recommend")
@Label("Recommendation")
@Category("Encore")
@Description("One recommendation request and the time spent in each stage")
@StackTrace(false)
final class RecommendEvent extends Event {

    @Label("History")
    @Description("Copying the listener's recent plays out of the feature store")
    @Timespan(Timespan.NANOSECONDS)
    long historyNanos;

    @Label("Encode")
    @Description("Running the model that turns the history into a taste vector")
    @Timespan(Timespan.NANOSECONDS)
    long encodeNanos;

    @Label("Retrieve")
    @Description("Searching the index for the best tracks")
    @Timespan(Timespan.NANOSECONDS)
    long retrieveNanos;

    @Label("Features")
    @Description("Reading the ranker's features for every candidate")
    @Timespan(Timespan.NANOSECONDS)
    long featureNanos;

    @Label("Rank")
    @Description("Scoring the candidates and picking the best")
    @Timespan(Timespan.NANOSECONDS)
    long rankNanos;

    @Label("Candidates")
    int candidates;

    @Label("Returned")
    int returned;
}
