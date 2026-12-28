package dev.encore.bench;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import org.junit.jupiter.api.Test;

class HttpTargetTest {

    /** A stand-in for the service that records what it is sent. */
    private static HttpServer server(List<String> seen) throws IOException {
        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/", exchange -> {
            String body = new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
            seen.add(exchange.getRequestMethod() + " " + exchange.getRequestURI() + " " + body
                    + " " + exchange.getRequestHeaders().getFirst("Content-Type"));
            reply(exchange, exchange.getRequestURI().getPath().startsWith("/missing") ? 404 : 200, "{\"status\":\"ok\"}");
        });
        server.start();
        return server;
    }

    private static void reply(HttpExchange exchange, int status, String body) throws IOException {
        byte[] bytes = body.getBytes(StandardCharsets.UTF_8);
        exchange.sendResponseHeaders(status, bytes.length);
        exchange.getResponseBody().write(bytes);
        exchange.close();
    }

    @Test
    void sendsTheRequestsTheServiceExpects() throws Exception {
        List<String> seen = new CopyOnWriteArrayList<>();
        HttpServer server = server(seen);
        try {
            String base = "http://127.0.0.1:" + server.getAddress().getPort();
            HttpTarget target = new HttpTarget(base + "/");
            assertEquals("{\"status\":\"ok\"}", target.health());
            target.recommend(7, 10);
            target.listen(7, 101);
            assertEquals(List.of(
                    "GET /health  null",
                    "GET /recommendations?listener=7&k=10  null",
                    "POST /events {\"listener\":7,\"track\":101} application/json"), seen);

            // Anything but a 200 is a failure, which the load test counts as an error.
            HttpTarget wrongPath = new HttpTarget(base + "/missing");
            assertThrows(IOException.class, wrongPath::health);
        } finally {
            server.stop(0);
        }
    }
}
