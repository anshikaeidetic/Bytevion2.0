package main

import (
	"encoding/json"
	"io"
	"net/http"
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
	content, usage, _ := extractGenerateContent([]byte(`{"candidates":[{"content":{"parts":[{"text":"hello"},{"text":" world"}]}}],"usageMetadata":{"promptTokenCount":7,"candidatesTokenCount":3,"totalTokenCount":10}}`))
	if content != "hello world" {
		t.Fatalf("content mismatch: %q", content)
	}
	if usage["prompt_tokens"].(float64) != 7 || usage["completion_tokens"].(float64) != 3 {
		t.Fatalf("usage mismatch: %#v", usage)
	}
}

func TestExtractNativeContentVariants(t *testing.T) {
	chatContent, chatUsage, chatMeta := extractNativeContent([]byte(`{"choices":[{"message":{"content":"chat output"}}],"usage":{"prompt_tokens":2},"byte":{"latency_saved_ms":5}}`), "byte_native_chat")
	if chatContent != "chat output" || chatUsage["prompt_tokens"].(float64) != 2 || chatMeta["latency_saved_ms"].(float64) != 5 {
		t.Fatalf("chat extraction mismatch: %q %#v %#v", chatContent, chatUsage, chatMeta)
	}
	messageContent, _, _ := extractNativeContent([]byte(`{"content":[{"type":"text","text":"message"},{"type":"text","text":" output"}]}`), "byte_native_messages")
	if messageContent != "message output" {
		t.Fatalf("messages extraction mismatch: %q", messageContent)
	}
}
