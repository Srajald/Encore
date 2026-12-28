package dev.encore.replay;

import java.util.BitSet;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * NDCG, Recall and Coverage, defined exactly as in the Python evaluation
 * (and the Yambda benchmark) so the two sides can be compared number for number.
 */
public final class RankingMetrics {

    private RankingMetrics() {
    }

    /**
     * @param ranked   one list of track ids per listener, best first
     * @param targets  for the same listeners, the tracks they went on to play
     *                 (repeat plays kept), or null for a listener with none
     * @param numItems size of the training catalogue, the base for coverage
     */
    public static Map<String, Double> evaluate(int[][] ranked, int[][] targets, int numItems, int... ks) {
        Map<String, Double> result = new LinkedHashMap<>();
        for (int k : ks) {
            double recall = 0;
            double ndcg = 0;
            int listeners = 0;
            BitSet shown = new BitSet();
            for (int u = 0; u < ranked.length; u++) {
                int width = Math.min(k, ranked[u].length);
                for (int i = 0; i < width; i++) {
                    shown.set(ranked[u][i]);
                }
                if (targets[u] == null) {
                    continue;
                }
                listeners++;
                int hits = 0;
                double gain = 0;
                for (int i = 0; i < width; i++) {
                    if (contains(targets[u], ranked[u][i])) {
                        hits++;
                        gain += discount(i);
                    }
                }
                double ideal = 0;
                for (int i = 0; i < Math.min(targets[u].length, k); i++) {
                    ideal += discount(i);
                }
                recall += (double) hits / Math.min(targets[u].length, k);
                ndcg += gain / ideal;
            }
            result.put("ndcg@" + k, ndcg / listeners);
            result.put("recall@" + k, recall / listeners);
            result.put("coverage@" + k, (double) shown.cardinality() / numItems);
        }
        return result;
    }

    static double discount(int position) {
        return 1.0 / (Math.log(position + 2) / Math.log(2));
    }

    private static boolean contains(int[] values, int wanted) {
        for (int value : values) {
            if (value == wanted) {
                return true;
            }
        }
        return false;
    }
}
