package main

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func floatPtr(value float64) *float64 {
	return &value
}

func intPtr(value int) *int {
	return &value
}

func outboundBody(t *testing.T, request *http.Request) map[string]any {
	t.Helper()
	raw, err := io.ReadAll(request.Body)
	if err != nil {
		t.Fatalf("read body: %v", err)
	}
	var body map[string]any
	if err := json.Unmarshal(raw, &body); err != nil {
		t.Fatalf("decode body: %v", err)
	}
	return body
}

func TestBuildChatOutboundPreservesNativeModelAndMinimalDefaults(t *testing.T) {
	outbound, err := buildChatOutbound(byteExecuteRequest{
		EndpointURL:    "https://provider.test/v1",
		SecretKey:      "secret",
		ModelRef:       "native-model-1",
		Messages:       []byteMessage{{Role: "user", Content: "hello"}},
		Temperature:    floatPtr(0.2),
		ResponseFormat: map[string]any{"type": "json_object"},
	})
	if err != nil {
		t.Fatalf("build outbound: %v", err)
	}
	if outbound.URL.String() != "https://provider.test/v1/chat/completions" {
		t.Fatalf("unexpected target: %s", outbound.URL.String())
	}
	if got := outbound.Header.Get("Authorization"); got != "Bearer secret" {
		t.Fatalf("authorization header mismatch: %q", got)
	}
	body := outboundBody(t, outbound)
	if body["model"] != "native-model-1" {
		t.Fatalf("model was changed: %#v", body["model"])
	}
	if _, ok := body["max_tokens"]; ok {
		t.Fatalf("unexpected max_tokens default in payload")
	}
	if _, ok := body["stream"]; ok {
		t.Fatalf("unexpected stream default in payload")
	}
	if _, ok := body["tools"]; ok {
		t.Fatalf("unexpected tools field in minimal payload")
	}
}

func TestBuildMessagesOutboundMapsSystemAndRoles(t *testing.T) {
	outbound, err := buildMessagesOutbound(byteExecuteRequest{
		EndpointURL:        "https://messages.test",
		SecretKey:          "secret",
		ModelRef:           "native-message-model",
		MaxTokens:          intPtr(256),
		PromptCacheEnabled: true,
		Messages: []byteMessage{
			{Role: "system", Content: "stable instruction"},
			{Role: "assistant", Content: "prior answer"},
			{Role: "tool", Content: "tool result"},
		},
	})
	if err != nil {
		t.Fatalf("build outbound: %v", err)
	}
	if outbound.URL.String() != "https://messages.test/messages" {
		t.Fatalf("unexpected target: %s", outbound.URL.String())
	}
	if got := outbound.Header.Get(fromCodes([]int{120, 45, 97, 112, 105, 45, 107, 101, 121})); got != "secret" {
		t.Fatalf("secret header mismatch: %q", got)
	}
	body := outboundBody(t, outbound)
	if body["model"] != "native-message-model" {
		t.Fatalf("model was changed: %#v", body["model"])
	}
	if body["max_tokens"].(float64) != 256 {
		t.Fatalf("max_tokens mismatch: %#v", body["max_tokens"])
	}
	system, ok := body["system"].([]any)
	if !ok || len(system) != 1 {
		t.Fatalf("system cache block missing: %#v", body["system"])
	}
	messages := body["messages"].([]any)
	first := messages[0].(map[string]any)
	second := messages[1].(map[string]any)
	if first["role"] != "assistant" || second["role"] != "user" {
		t.Fatalf("role mapping mismatch: %#v", messages)
	}
	if _, ok := body["tools"]; ok {
		t.Fatalf("unexpected tools field when no tools were sent")
	}
	if _, ok := body["tool_choice"]; ok {
		t.Fatalf("unexpected tool_choice field when no tools were sent")
	}
}

func TestBuildGenerateOutboundPayloadAndExtraction(t *testing.T) {
	outbound, err := buildGenerateOutbound(byteExecuteRequest{
		EndpointURL:       "https://generate.test/v1",
		SecretKey:         "secret",
		ModelRef:          "models/native-generate-model",
		MaxTokens:         intPtr(128),
		ThinkingBudget:    intPtr(64),
		CachedContentName: "cachedContents/abc",
		Messages: []byteMessage{
			{Role: "system", Content: "system guide"},
			{Role: "assistant", Content: "old answer"},
			{Role: "user", Content: "new prompt"},
		},
	})
	if err != nil {
		t.Fatalf("build outbound: %v", err)
	}
	if !strings.Contains(outbound.URL.String(), "/models/native-generate-model:generateContent?key=secret") {
		t.Fatalf("unexpected target: %s", outbound.URL.String())
	}
	body := outboundBody(t, outbound)
	if body["cachedContent"] != "cachedContents/abc" {
		t.Fatalf("cached content missing: %#v", body["cachedContent"])
	}
	config := body["generationConfig"].(map[string]any)
	if config["maxOutputTokens"].(float64) != 128 {
		t.Fatalf("maxOutputTokens mismatch: %#v", config)
	}
	thinking := config["thinkingConfig"].(map[string]any)
	if thinking["thinkingBudget"].(float64) != 64 {
		t.Fatalf("thinking budget mismatch: %#v", thinking)
	}
	if _, ok := body["tools"]; ok {
		t.Fatalf("unexpected tools field when no tools were sent")
	}
	if _, ok := body["toolConfig"]; ok {
		t.Fatalf("unexpected toolConfig field when no tools were sent")
	}
	content, usage, _, toolCalls := extractGenerateContent([]byte(`{"candidates":[{"content":{"parts":[{"text":"hello"},{"text":" world"}]}}],"usageMetadata":{"promptTokenCount":7,"candidatesTokenCount":3,"totalTokenCount":10}}`))
	if content != "hello world" {
		t.Fatalf("content mismatch: %q", content)
	}
	if usage["prompt_tokens"].(float64) != 7 || usage["completion_tokens"].(float64) != 3 {
		t.Fatalf("usage mismatch: %#v", usage)
	}
	if toolCalls != nil {
		t.Fatalf("unexpected tool calls in text-only generate response: %#v", toolCalls)
	}
}

func TestExtractNativeContentVariants(t *testing.T) {
	chatContent, chatUsage, chatMeta, chatTools := extractNativeContent([]byte(`{"choices":[{"message":{"content":"chat output"}}],"usage":{"prompt_tokens":2},"byte":{"latency_saved_ms":5}}`), "byte_native_chat")
	if chatContent != "chat output" || chatUsage["prompt_tokens"].(float64) != 2 || chatMeta["latency_saved_ms"].(float64) != 5 {
		t.Fatalf("chat extraction mismatch: %q %#v %#v", chatContent, chatUsage, chatMeta)
	}
	if chatTools != nil {
		t.Fatalf("unexpected tool calls in text-only chat response: %#v", chatTools)
	}
	messageContent, _, _, messageTools := extractNativeContent([]byte(`{"content":[{"type":"text","text":"message"},{"type":"text","text":" output"}]}`), "byte_native_messages")
	if messageContent != "message output" {
		t.Fatalf("messages extraction mismatch: %q", messageContent)
	}
	if messageTools != nil {
		t.Fatalf("unexpected tool calls in text-only messages response: %#v", messageTools)
	}
}

func openAIToolDef() any {
	return map[string]any{
		"type": "function",
		"function": map[string]any{
			"name":        "get_weather",
			"description": "Look up the weather",
			"parameters": map[string]any{
				"type":       "object",
				"properties": map[string]any{"city": map[string]any{"type": "string"}},
			},
		},
	}
}

func firstToolCall(t *testing.T, calls []map[string]any) (string, map[string]any) {
	t.Helper()
	if len(calls) != 1 {
		t.Fatalf("expected exactly one tool call, got %#v", calls)
	}
	fn, ok := calls[0]["function"].(map[string]any)
	if !ok {
		t.Fatalf("tool call missing function object: %#v", calls[0])
	}
	if calls[0]["type"] != "function" {
		t.Fatalf("tool call type mismatch: %#v", calls[0])
	}
	return strings.TrimSpace(toStringField(fn["arguments"])), fn
}

func toStringField(value any) string {
	if text, ok := value.(string); ok {
		return text
	}
	return ""
}

func TestBuildMessagesOutboundForwardsTools(t *testing.T) {
	outbound, err := buildMessagesOutbound(byteExecuteRequest{
		EndpointURL: "https://messages.test",
		SecretKey:   "secret",
		ModelRef:    "native-message-model",
		Messages:    []byteMessage{{Role: "user", Content: "weather?"}},
		Tools:       []any{openAIToolDef()},
		ToolChoice:  "required",
	})
	if err != nil {
		t.Fatalf("build outbound: %v", err)
	}
	body := outboundBody(t, outbound)
	tools, ok := body["tools"].([]any)
	if !ok || len(tools) != 1 {
		t.Fatalf("anthropic tools missing: %#v", body["tools"])
	}
	tool := tools[0].(map[string]any)
	if tool["name"] != "get_weather" {
		t.Fatalf("tool name mismatch: %#v", tool)
	}
	if _, ok := tool["input_schema"].(map[string]any); !ok {
		t.Fatalf("anthropic tool must carry input_schema: %#v", tool)
	}
	if _, ok := tool["function"]; ok {
		t.Fatalf("anthropic tool must not carry the openai function wrapper: %#v", tool)
	}
	choice, ok := body["tool_choice"].(map[string]any)
	if !ok || choice["type"] != "any" {
		t.Fatalf("required must map to anthropic any: %#v", body["tool_choice"])
	}
}

func TestBuildMessagesOutboundNamedToolChoice(t *testing.T) {
	outbound, err := buildMessagesOutbound(byteExecuteRequest{
		EndpointURL: "https://messages.test",
		ModelRef:    "m",
		Messages:    []byteMessage{{Role: "user", Content: "hi"}},
		Tools:       []any{openAIToolDef()},
		ToolChoice:  map[string]any{"type": "function", "function": map[string]any{"name": "get_weather"}},
	})
	if err != nil {
		t.Fatalf("build outbound: %v", err)
	}
	body := outboundBody(t, outbound)
	choice := body["tool_choice"].(map[string]any)
	if choice["type"] != "tool" || choice["name"] != "get_weather" {
		t.Fatalf("named tool_choice mismatch: %#v", choice)
	}
}

func TestBuildGenerateOutboundForwardsTools(t *testing.T) {
	outbound, err := buildGenerateOutbound(byteExecuteRequest{
		EndpointURL: "https://generate.test/v1",
		SecretKey:   "secret",
		ModelRef:    "models/gemini",
		Messages:    []byteMessage{{Role: "user", Content: "weather?"}},
		Tools:       []any{openAIToolDef()},
		ToolChoice:  "required",
	})
	if err != nil {
		t.Fatalf("build outbound: %v", err)
	}
	body := outboundBody(t, outbound)
	tools, ok := body["tools"].([]any)
	if !ok || len(tools) != 1 {
		t.Fatalf("gemini tools missing: %#v", body["tools"])
	}
	wrapper := tools[0].(map[string]any)
	declarations, ok := wrapper["functionDeclarations"].([]any)
	if !ok || len(declarations) != 1 {
		t.Fatalf("gemini functionDeclarations missing: %#v", wrapper)
	}
	decl := declarations[0].(map[string]any)
	if decl["name"] != "get_weather" {
		t.Fatalf("declaration name mismatch: %#v", decl)
	}
	if _, ok := decl["parameters"].(map[string]any); !ok {
		t.Fatalf("declaration must carry parameters: %#v", decl)
	}
	cfg := body["toolConfig"].(map[string]any)
	fcc := cfg["functionCallingConfig"].(map[string]any)
	if fcc["mode"] != "ANY" {
		t.Fatalf("required must map to gemini ANY mode: %#v", fcc)
	}
}

func TestExtractMessagesContentParsesToolUse(t *testing.T) {
	content, _, _, calls := extractMessagesContent([]byte(`{"content":[{"type":"text","text":"checking"},{"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Paris"}}]}`))
	if content != "checking" {
		t.Fatalf("text content mismatch: %q", content)
	}
	args, fn := firstToolCall(t, calls)
	if calls[0]["id"] != "toolu_1" || fn["name"] != "get_weather" {
		t.Fatalf("tool call id/name mismatch: %#v", calls[0])
	}
	if args != `{"city":"Paris"}` {
		t.Fatalf("anthropic arguments mismatch: %q", args)
	}
}

func TestExtractGenerateContentParsesFunctionCall(t *testing.T) {
	content, _, _, calls := extractGenerateContent([]byte(`{"candidates":[{"content":{"parts":[{"text":"ok"},{"functionCall":{"name":"get_weather","args":{"city":"Rome"}}}]}}]}`))
	if content != "ok" {
		t.Fatalf("text content mismatch: %q", content)
	}
	args, fn := firstToolCall(t, calls)
	if fn["name"] != "get_weather" {
		t.Fatalf("gemini function name mismatch: %#v", fn)
	}
	if args != `{"city":"Rome"}` {
		t.Fatalf("gemini arguments mismatch: %q", args)
	}
}

func TestExtractContentPassesOpenAIToolCalls(t *testing.T) {
	_, _, _, calls := extractContent([]byte(`{"choices":[{"message":{"content":null,"tool_calls":[{"id":"call_x","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Oslo\"}"}}]}}]}`))
	args, fn := firstToolCall(t, calls)
	if calls[0]["id"] != "call_x" || fn["name"] != "get_weather" {
		t.Fatalf("openai tool call mismatch: %#v", calls[0])
	}
	if args != `{"city":"Oslo"}` {
		t.Fatalf("openai arguments mismatch: %q", args)
	}
}

func TestStreamExtractorAnthropicReassemblesToolCall(t *testing.T) {
	extractor := newStreamExtractor()
	frames := []string{
		`{"type":"message_start","message":{"usage":{"input_tokens":3}}}`,
		`{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_9","name":"get_weather"}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"city\":"}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"\"Berlin\"}"}}`,
		`{"type":"content_block_stop","index":0}`,
		`{"type":"message_delta","delta":{"stop_reason":"tool_use"}}`,
	}
	var emitted []map[string]any
	finish := ""
	for _, frame := range frames {
		var payload map[string]any
		if err := json.Unmarshal([]byte(frame), &payload); err != nil {
			t.Fatalf("decode frame: %v", err)
		}
		delta := extractor.feed("byte_native_messages", payload)
		emitted = append(emitted, delta.ToolCalls...)
		if delta.FinishReason != "" {
			finish = delta.FinishReason
		}
	}
	if finish != "tool_use" {
		t.Fatalf("finish reason mismatch: %q", finish)
	}
	args, fn := firstToolCall(t, emitted)
	if emitted[0]["id"] != "toolu_9" || fn["name"] != "get_weather" {
		t.Fatalf("reassembled tool call mismatch: %#v", emitted[0])
	}
	if args != `{"city":"Berlin"}` {
		t.Fatalf("reassembled arguments mismatch: %q", args)
	}
	if emitted[0]["index"] != 0 {
		t.Fatalf("streamed tool call must carry an index: %#v", emitted[0])
	}
}

func TestStreamExtractorAnthropicTextOnly(t *testing.T) {
	extractor := newStreamExtractor()
	var payload map[string]any
	_ = json.Unmarshal([]byte(`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hello"}}`), &payload)
	delta := extractor.feed("byte_native_messages", payload)
	if delta.Text != "hello" {
		t.Fatalf("text delta mismatch: %q", delta.Text)
	}
	if delta.ToolCalls != nil {
		t.Fatalf("text delta must not produce tool calls: %#v", delta.ToolCalls)
	}
}

func TestStreamExtractorGeminiFunctionCall(t *testing.T) {
	extractor := newStreamExtractor()
	var payload map[string]any
	_ = json.Unmarshal([]byte(`{"candidates":[{"content":{"parts":[{"functionCall":{"name":"get_weather","args":{"city":"Kyoto"}}}]},"finishReason":"STOP"}]}`), &payload)
	delta := extractor.feed("byte_native_generate", payload)
	if delta.FinishReason != "STOP" {
		t.Fatalf("finish reason mismatch: %q", delta.FinishReason)
	}
	args, fn := firstToolCall(t, delta.ToolCalls)
	if fn["name"] != "get_weather" || args != `{"city":"Kyoto"}` {
		t.Fatalf("gemini stream tool call mismatch: %#v", delta.ToolCalls)
	}
}

func TestStreamExtractorCompatibleToolCallDelta(t *testing.T) {
	extractor := newStreamExtractor()
	var payload map[string]any
	_ = json.Unmarshal([]byte(`{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_z","type":"function","function":{"name":"get_weather","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}`), &payload)
	delta := extractor.feed("byte_native_chat", payload)
	if delta.FinishReason != "tool_calls" {
		t.Fatalf("finish reason mismatch: %q", delta.FinishReason)
	}
	if len(delta.ToolCalls) != 1 || delta.ToolCalls[0]["id"] != "call_z" {
		t.Fatalf("compatible stream tool call mismatch: %#v", delta.ToolCalls)
	}
}

func TestSSEFramesSplitsDataLines(t *testing.T) {
	payloads, remainder := sseFrames("data: {\"a\":1}\n\ndata: {\"b\":2}\n\ndata: {\"c\"")
	if len(payloads) != 2 || payloads[0] != `{"a":1}` || payloads[1] != `{"b":2}` {
		t.Fatalf("frame split mismatch: %#v", payloads)
	}
	if remainder != `data: {"c"` {
		t.Fatalf("remainder mismatch: %q", remainder)
	}
}

// decodeEmittedFrames parses the gateway's own emitted SSE output back into the
// per-frame JSON objects, dropping the terminal [DONE] marker.
func decodeEmittedFrames(t *testing.T, raw string) []map[string]any {
	t.Helper()
	payloads, _ := sseFrames(raw)
	frames := []map[string]any{}
	for _, payload := range payloads {
		if payload == "[DONE]" {
			continue
		}
		var frame map[string]any
		if err := json.Unmarshal([]byte(payload), &frame); err != nil {
			t.Fatalf("decode emitted frame %q: %v", payload, err)
		}
		frames = append(frames, frame)
	}
	return frames
}

func frameDelta(t *testing.T, frame map[string]any) map[string]any {
	t.Helper()
	choices, ok := frame["choices"].([]any)
	if !ok || len(choices) == 0 {
		t.Fatalf("frame missing choices: %#v", frame)
	}
	choice := choices[0].(map[string]any)
	delta, ok := choice["delta"].(map[string]any)
	if !ok {
		t.Fatalf("choice missing delta: %#v", choice)
	}
	return delta
}

func TestStreamNormalizedAnthropicEndToEnd(t *testing.T) {
	upstream := "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":4}}}\n\n" +
		"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n" +
		"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi\"}}\n\n" +
		"data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_5\",\"name\":\"get_weather\"}}\n\n" +
		"data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"city\\\":\"}}\n\n" +
		"data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\\\"Paris\\\"}\"}}\n\n" +
		"data: {\"type\":\"content_block_stop\",\"index\":1}\n\n" +
		"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}\n\n"
	recorder := httptest.NewRecorder()
	streamNormalized(recorder, strings.NewReader(upstream), "byte_native_messages", nil)
	out := recorder.Body.String()
	if !strings.HasSuffix(strings.TrimSpace(out), "data: [DONE]") {
		t.Fatalf("normalized stream must end with [DONE]: %q", out)
	}
	frames := decodeEmittedFrames(t, out)
	sawText := false
	var toolCall map[string]any
	finish := ""
	for _, frame := range frames {
		delta := frameDelta(t, frame)
		if delta["content"] == "Hi" {
			sawText = true
		}
		if calls, ok := delta["tool_calls"].([]any); ok && len(calls) > 0 {
			toolCall = calls[0].(map[string]any)
		}
		choice := frame["choices"].([]any)[0].(map[string]any)
		if fr, ok := choice["finish_reason"].(string); ok && fr != "" {
			finish = fr
		}
	}
	if !sawText {
		t.Fatalf("expected a text delta in the normalized stream: %q", out)
	}
	if toolCall == nil {
		t.Fatalf("expected a reassembled tool call in the normalized stream: %q", out)
	}
	fn := toolCall["function"].(map[string]any)
	if fn["name"] != "get_weather" || fn["arguments"] != `{"city":"Paris"}` {
		t.Fatalf("normalized tool call mismatch: %#v", toolCall)
	}
	if finish != "tool_use" {
		t.Fatalf("expected tool_use finish reason: %q", finish)
	}
}

func TestStreamNormalizedGeminiBareJSONChunks(t *testing.T) {
	// Gemini streams bare JSON objects (data: prefixed under alt=sse); verify the
	// functionCall is normalized into the OpenAI tool_calls shape.
	upstream := "data: {\"candidates\":[{\"content\":{\"parts\":[{\"functionCall\":{\"name\":\"get_weather\",\"args\":{\"city\":\"Rome\"}}}]},\"finishReason\":\"STOP\"}]}\n\n"
	recorder := httptest.NewRecorder()
	streamNormalized(recorder, strings.NewReader(upstream), "byte_native_generate", nil)
	frames := decodeEmittedFrames(t, recorder.Body.String())
	var toolCall map[string]any
	for _, frame := range frames {
		delta := frameDelta(t, frame)
		if calls, ok := delta["tool_calls"].([]any); ok && len(calls) > 0 {
			toolCall = calls[0].(map[string]any)
		}
	}
	if toolCall == nil {
		t.Fatalf("expected a normalized gemini tool call: %q", recorder.Body.String())
	}
	fn := toolCall["function"].(map[string]any)
	if fn["name"] != "get_weather" || fn["arguments"] != `{"city":"Rome"}` {
		t.Fatalf("normalized gemini tool call mismatch: %#v", toolCall)
	}
}

func TestInteractionsNativeBodyAndStreamExtraction(t *testing.T) {
	if got := normalizeAdapter("byte_generative", "interactions"); got != "byte_native_interactions" {
		t.Fatalf("interaction adapter mismatch: %q", got)
	}
	outbound, err := buildNativeOutbound(byteExecuteRequest{
		AdapterProfile:    "byte_generative",
		SecretKey:         "secret",
		ModelRef:          "gemini-3.5-flash",
		NativeAPISurface:  "interactions",
		NativeOutboundURL: "https://generativelanguage.googleapis.com/v1beta/interactions?key=secret",
		NativeRequestBody: map[string]any{
			"model":                   "caller-model",
			"input":                   "hello",
			"previous_interaction_id": "v1_previous",
			"store":                   false,
		},
	})
	if err != nil {
		t.Fatalf("build native interaction: %v", err)
	}
	body := outboundBody(t, outbound)
	if body["model"] != "gemini-3.5-flash" || body["previous_interaction_id"] != "v1_previous" || body["store"] != false {
		t.Fatalf("native interaction fields changed: %#v", body)
	}
	delta := feedInteractions(map[string]any{
		"event_type": "step.delta",
		"delta":      map[string]any{"type": "text", "text": "part"},
	})
	if delta.Text != "part" {
		t.Fatalf("interaction delta mismatch: %#v", delta)
	}
	done := feedInteractions(map[string]any{
		"event_type":  "interaction.completed",
		"interaction": map[string]any{"usage": map[string]any{"total_tokens": float64(7)}},
	})
	if done.FinishReason != "stop" || done.Usage["total_tokens"] != float64(7) {
		t.Fatalf("interaction completion mismatch: %#v", done)
	}
}

func TestWriteNormalizedFrameShape(t *testing.T) {
	recorder := httptest.NewRecorder()
	ok := writeNormalizedFrame(recorder, streamDelta{Text: "hello", FinishReason: "stop", Usage: map[string]any{"prompt_tokens": 3}})
	if !ok {
		t.Fatalf("write should succeed")
	}
	frames := decodeEmittedFrames(t, recorder.Body.String())
	if len(frames) != 1 {
		t.Fatalf("expected one frame: %#v", frames)
	}
	delta := frameDelta(t, frames[0])
	if delta["content"] != "hello" {
		t.Fatalf("content mismatch: %#v", delta)
	}
	choice := frames[0]["choices"].([]any)[0].(map[string]any)
	if choice["finish_reason"] != "stop" {
		t.Fatalf("finish reason mismatch: %#v", choice)
	}
	if usage, ok := frames[0]["usage"].(map[string]any); !ok || usage["prompt_tokens"].(float64) != 3 {
		t.Fatalf("usage mismatch: %#v", frames[0]["usage"])
	}
}
