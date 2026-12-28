package dev.encore.recommend;

import dev.encore.index.Dot;
import dev.encore.index.ExactSearch;
import dev.encore.index.Hits;
import dev.encore.index.HnswIndex;
import dev.encore.index.TrackVectors;
import java.util.function.IntPredicate;

/** Finds the catalogue rows that score highest against a taste vector. */
public interface Retriever {

    /** A null filter allows every row. */
    Hits search(float[] taste, int k, IntPredicate allowed);

    /** Scores every track. Used to check the index, and for parity with the Python evaluation. */
    static Retriever exact(TrackVectors tracks, Dot dot) {
        return (taste, k, allowed) -> ExactSearch.search(tracks, taste, k, allowed, dot);
    }

    static Retriever hnsw(HnswIndex index, int ef) {
        return (taste, k, allowed) -> index.search(taste, k, ef, allowed);
    }
}
