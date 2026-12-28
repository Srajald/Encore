package dev.encore.replay;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.Map;
import org.junit.jupiter.api.Test;

class RankingMetricsTest {

    /** The same case, with the same expected values, as the Python metrics test. */
    @Test
    void matchesTheHandComputedCaseUsedOnThePythonSide() {
        int[][] ranked = {{10, 11, 12, 13}, {20, 21, 22, 23}, {30, 31, 32, 33}};
        // Listener 0 hits ranks 2 and 4, and a repeat play lengthens the target list.
        // Listener 1 has one target, found at rank 1. Listener 2 has no targets.
        int[][] targets = {{11, 13, 13, 99}, {20}, null};
        Map<String, Double> result = RankingMetrics.evaluate(ranked, targets, 100, 2, 4);

        double d0 = RankingMetrics.discount(0);
        double d1 = RankingMetrics.discount(1);
        double d2 = RankingMetrics.discount(2);
        double d3 = RankingMetrics.discount(3);
        assertEquals((1.0 / 2 + 1) / 2, result.get("recall@2"), 1e-12);
        assertEquals((2.0 / 4 + 1) / 2, result.get("recall@4"), 1e-12);
        assertEquals((d1 / (d0 + d1) + 1) / 2, result.get("ndcg@2"), 1e-12);
        assertEquals(((d1 + d3) / (d0 + d1 + d2 + d3) + 1) / 2, result.get("ndcg@4"), 1e-12);
        assertEquals(6.0 / 100, result.get("coverage@2"), 1e-12);
        assertEquals(1.0, d0, 1e-12);
    }
}
