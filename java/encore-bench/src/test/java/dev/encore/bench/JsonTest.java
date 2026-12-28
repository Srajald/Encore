package dev.encore.bench;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class JsonTest {

    @Test
    void writesNestedValuesInOrder() {
        Map<String, Object> value = new LinkedHashMap<>();
        value.put("name", "Engine \"G1\"\n");
        value.put("tracks", new int[] {3, 1, 2});
        value.put("share", 0.25);
        value.put("ok", true);
        value.put("rows", List.of(Map.of("ef", 80), List.of()));
        value.put("missing", null);
        assertEquals("{\"name\":\"Engine \\\"G1\\\"\\n\",\"tracks\":[3,1,2],\"share\":0.250000,\"ok\":true,"
                + "\"rows\":[{\"ef\":80},[]],\"missing\":null}", Json.text(value));
    }

    @Test
    void aFigureThatCouldNotBeComputedIsNull() {
        // Dividing by zero plays gives NaN, which JSON cannot hold; the page shows such a figure as absent.
        assertEquals("[null,null,1.50000e+06]", Json.text(List.of(Double.NaN, Double.POSITIVE_INFINITY, 1.5e6)));
    }
}
