package com.arize.instrumentation.springAI;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.arize.instrumentation.OITracer;
import com.arize.instrumentation.TraceConfig;
import com.arize.semconv.trace.SemanticConventions;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import io.opentelemetry.api.common.AttributeKey;
import io.opentelemetry.sdk.testing.exporter.InMemorySpanExporter;
import io.opentelemetry.sdk.trace.SdkTracerProvider;
import io.opentelemetry.sdk.trace.data.SpanData;
import io.opentelemetry.sdk.trace.export.SimpleSpanProcessor;
import java.util.List;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.ToolResponseMessage;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.observation.ChatModelObservationContext;
import org.springframework.ai.chat.prompt.Prompt;

class SpringAIInstrumentorToolResponseTest {

    private final ObjectMapper objectMapper = new ObjectMapper();
    private InMemorySpanExporter spanExporter;
    private SdkTracerProvider tracerProvider;
    private SpringAIInstrumentor instrumentor;

    @BeforeEach
    void setUp() {
        spanExporter = InMemorySpanExporter.create();
        tracerProvider = SdkTracerProvider.builder()
                .addSpanProcessor(SimpleSpanProcessor.create(spanExporter))
                .build();
        instrumentor = new SpringAIInstrumentor(new OITracer(tracerProvider.get("test"), TraceConfig.getDefault()));
    }

    @AfterEach
    void tearDown() {
        tracerProvider.close();
    }

    @Test
    void recordsEveryResponseOfToolResponseMessage() throws Exception {
        List<Message> messages = List.of(
                new UserMessage("What is the weather in Paris and Oslo?"),
                new ToolResponseMessage(List.of(
                        new ToolResponseMessage.ToolResponse("call_1", "get_weather", "{\"city\":\"Paris\",\"c\":18}"),
                        new ToolResponseMessage.ToolResponse("call_2", "get_weather", "{\"city\":\"Oslo\",\"c\":4}"))));

        ChatModelObservationContext context = mock(ChatModelObservationContext.class);
        when(context.getRequest()).thenReturn(new Prompt(messages));

        instrumentor.onStart(context);
        instrumentor.onStop(context);

        List<SpanData> spans = spanExporter.getFinishedSpanItems();
        assertThat(spans).hasSize(1);
        SpanData span = spans.get(0);

        assertThat(span.getAttributes().get(AttributeKey.stringKey("llm.input_messages.1.message.role")))
                .isEqualTo("tool");
        assertThat(span.getAttributes().get(AttributeKey.stringKey("llm.input_messages.1.message.tool_call_id")))
                .isEqualTo("call_1");
        assertThat(span.getAttributes().get(AttributeKey.stringKey("llm.input_messages.1.message.content")))
                .isEqualTo("{\"city\":\"Paris\",\"c\":18}");

        assertThat(span.getAttributes().get(AttributeKey.stringKey("llm.input_messages.2.message.role")))
                .isEqualTo("tool");
        assertThat(span.getAttributes().get(AttributeKey.stringKey("llm.input_messages.2.message.tool_call_id")))
                .isEqualTo("call_2");
        assertThat(span.getAttributes().get(AttributeKey.stringKey("llm.input_messages.2.message.content")))
                .isEqualTo("{\"city\":\"Oslo\",\"c\":4}");

        assertThat(span.getAttributes().get(AttributeKey.stringKey("llm.input_messages.3.message.role")))
                .isNull();

        JsonNode inputValue = objectMapper.readTree(
                span.getAttributes().get(AttributeKey.stringKey(SemanticConventions.INPUT_VALUE)));
        assertThat(inputValue).hasSize(3);
        assertThat(inputValue.get(1).get("role").asText()).isEqualTo("tool");
        assertThat(inputValue.get(1).get("tool_call_id").asText()).isEqualTo("call_1");
        assertThat(inputValue.get(1).get("content").asText()).isEqualTo("{\"city\":\"Paris\",\"c\":18}");
        assertThat(inputValue.get(2).get("role").asText()).isEqualTo("tool");
        assertThat(inputValue.get(2).get("tool_call_id").asText()).isEqualTo("call_2");
        assertThat(inputValue.get(2).get("content").asText()).isEqualTo("{\"city\":\"Oslo\",\"c\":4}");
    }
}
