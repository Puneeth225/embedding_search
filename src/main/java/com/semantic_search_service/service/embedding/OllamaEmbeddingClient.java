package com.semantic_search_service.service.embedding;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Component;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.Map;

@Component
@ConditionalOnProperty(
        name = "embedding.provider",
        havingValue = "ollama"
)
public class OllamaEmbeddingClient implements EmbeddingClient{
    private static final String EMBEDDING_ENDPOINT = "/api/embed";

    private final HttpClient httpClient;
    private final ObjectMapper mapper;
    private final String baseUrl;
    private final String model;

    public OllamaEmbeddingClient(
            ObjectMapper mapper,
            @Value("${ollama.base-url:http://localhost:11434}") String baseUrl,
            @Value("${ollama.embedding-model:nomic-embed-text}") String model) {

        this.mapper = mapper;
        this.baseUrl = baseUrl.replaceAll("/+$", "");
        this.model = model;

        this.httpClient = HttpClient.newBuilder()
                .connectTimeout(Duration.ofSeconds(10))
                .build();
    }

    @Override
    public float[] embed(String text) {
        try {
            HttpResponse<String> response = sendRequest(
                    text != null ? text : ""
            );

            validateResponse(response);

            return parseEmbedding(response.body());

        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new RuntimeException(
                    "Ollama embedding request was interrupted", e
            );
        } catch (RuntimeException e) {
            throw e;
        } catch (Exception e) {
            throw new RuntimeException(
                    "Failed to get embedding from Ollama", e
            );
        }
    }

    private HttpResponse<String> sendRequest(String text)
            throws Exception {

        String body = mapper.writeValueAsString(
                Map.of(
                        "model", model,
                        "input", text
                )
        );

        HttpRequest request = HttpRequest.newBuilder()
                .uri(URI.create(baseUrl + EMBEDDING_ENDPOINT))
                .header("Content-Type", "application/json")
                .timeout(Duration.ofSeconds(60))
                .POST(
                        HttpRequest.BodyPublishers.ofString(
                                body,
                                StandardCharsets.UTF_8
                        )
                )
                .build();

        return httpClient.send(
                request,
                HttpResponse.BodyHandlers.ofString(
                        StandardCharsets.UTF_8
                )
        );
    }

    private void validateResponse(HttpResponse<String> response) {
        if (response.statusCode() / 100 != 2) {
            throw new RuntimeException(
                    "Ollama embeddings failed: HTTP "
                            + response.statusCode()
                            + " body=" + response.body()
            );
        }
    }

    private float[] parseEmbedding(String responseBody)
            throws Exception {

        JsonNode embeddings = mapper.readTree(responseBody)
                .path("embeddings");

        if (!embeddings.isArray()
                || embeddings.isEmpty()
                || !embeddings.get(0).isArray()) {
            throw new IllegalStateException(
                    "Invalid embedding response from Ollama: "
                            + responseBody
            );
        }

        JsonNode embedding = embeddings.get(0);

        float[] result = new float[embedding.size()];

        for (int i = 0; i < embedding.size(); i++) {
            JsonNode value = embedding.get(i);

            if (!value.isNumber()) {
                throw new IllegalStateException(
                        "Invalid embedding value at index " + i
                );
            }

            result[i] = (float) value.asDouble();
        }

        if (result.length == 0) {
            throw new IllegalStateException(
                    "Ollama returned an empty embedding"
            );
        }

        return EmbeddingUtils.l2Normalized(result);
    }
}
