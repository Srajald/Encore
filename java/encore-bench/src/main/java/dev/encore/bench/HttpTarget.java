package dev.encore.bench;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;

/** The running service, reached over HTTP: the two calls the load test makes. */
final class HttpTarget {

    private final HttpClient client = HttpClient.newBuilder().version(HttpClient.Version.HTTP_1_1)
            .connectTimeout(Duration.ofSeconds(5)).build();
    private final String base;

    /** @param base for example http://localhost:8080 */
    HttpTarget(String base) {
        this.base = base.endsWith("/") ? base.substring(0, base.length() - 1) : base;
    }

    void recommend(int listener, int k) throws IOException, InterruptedException {
        send(HttpRequest.newBuilder(URI.create(base + "/recommendations?listener=" + listener + "&k=" + k)).GET());
    }

    /** Posts one full listen. The service stamps the time itself. */
    void listen(int listener, int track) throws IOException, InterruptedException {
        send(HttpRequest.newBuilder(URI.create(base + "/events"))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString("{\"listener\":" + listener + ",\"track\":" + track + "}")));
    }

    /** The body of GET /health, or an exception if the service does not answer. */
    String health() throws IOException, InterruptedException {
        return send(HttpRequest.newBuilder(URI.create(base + "/health")).GET());
    }

    private String send(HttpRequest.Builder request) throws IOException, InterruptedException {
        HttpResponse<String> response = client.send(request.timeout(Duration.ofSeconds(30)).build(),
                HttpResponse.BodyHandlers.ofString());
        if (response.statusCode() != 200) {
            throw new IOException("status " + response.statusCode() + " from " + response.uri());
        }
        return response.body();
    }
}
