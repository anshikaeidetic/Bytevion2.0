package main

import "testing"

func TestBuildChatOutboundPlacesXAIConversationAffinityHeader(t *testing.T) {
	outbound, err := buildChatOutbound(byteExecuteRequest{
		EndpointURL:         "https://api.x.ai/v1",
		SecretKey:           "secret",
		ModelRef:            "grok-4.5",
		Messages:            []byteMessage{{Role: "user", Content: "hello"}},
		PromptCacheAffinity: "byte-affinity",
	})
	if err != nil {
		t.Fatalf("build outbound: %v", err)
	}
	if got := outbound.Header.Get("x-grok-conv-id"); got != "byte-affinity" {
		t.Fatalf("cache affinity header mismatch: %q", got)
	}
	body := outboundBody(t, outbound)
	if _, ok := body["prompt_cache_affinity"]; ok {
		t.Fatalf("cache affinity leaked into request body")
	}
}

func TestBuildMessagesOutboundPlacesCacheGeometry(t *testing.T) {
	outbound, err := buildMessagesOutbound(byteExecuteRequest{
		EndpointURL:        "https://messages.test",
		SecretKey:          "secret",
		ModelRef:           "native-message-model",
		PromptCacheEnabled: true,
		PromptCacheTTL:     "1h",
		PromptCacheBreakpoints: []map[string]any{
			{"segment": "system"},
			{"segment": "tools"},
			{"segment": "stable_history"},
		},
		Messages: []byteMessage{
			{Role: "system", Content: "stable instruction"},
			{Role: "user", Content: "first task"},
			{Role: "assistant", Content: "first answer"},
			{Role: "user", Content: "next task"},
		},
		Tools: []any{openAIToolDef()},
	})
	if err != nil {
		t.Fatalf("build outbound: %v", err)
	}
	body := outboundBody(t, outbound)
	system := body["system"].([]any)[0].(map[string]any)
	if system["cache_control"].(map[string]any)["ttl"] != "1h" {
		t.Fatalf("system cache ttl missing: %#v", system)
	}
	messages := body["messages"].([]any)
	stable := messages[len(messages)-1].(map[string]any)["content"].([]any)
	if stable[len(stable)-1].(map[string]any)["cache_control"].(map[string]any)["ttl"] != "1h" {
		t.Fatalf("stable history cache breakpoint missing: %#v", stable)
	}
	tools := body["tools"].([]any)
	lastTool := tools[len(tools)-1].(map[string]any)
	if lastTool["cache_control"].(map[string]any)["ttl"] != "1h" {
		t.Fatalf("tools cache breakpoint missing: %#v", lastTool)
	}
}
