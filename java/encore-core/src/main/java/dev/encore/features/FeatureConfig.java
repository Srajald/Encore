package dev.encore.features;

/**
 * @param window      how many of a listener's most recent plays are kept
 * @param decayHours  one entry per popularity counter: a play loses 10% of its
 *                    weight for every this many hours of age
 */
public record FeatureConfig(int window, double... decayHours) {

    public static FeatureConfig standard() {
        return new FeatureConfig(200, 1, 24);
    }
}
