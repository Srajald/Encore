package dev.encore.recommend;

/** Turns a listening history into a taste vector. The trained model sits behind this. */
public interface TasteEncoder {

    /** How many plays the model reads. */
    int length();

    /**
     * @param history exactly {@link #length} entries, oldest first and left-padded
     *                with zeros; each entry is a catalogue row plus one
     */
    float[] encode(long[] history);
}
