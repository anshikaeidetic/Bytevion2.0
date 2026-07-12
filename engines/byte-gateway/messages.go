package main

import (
	"net/http"
	"strings"
)

func buildMessagesOutbound(request byteExecuteRequest) (*http.Request, error) {
	messages := make([]map[string]any, 0, len(request.Messages))
	systemParts := []string{}
	for _, message := range request.Messages {
		if message.Role == "system" {
			systemParts = append(systemParts, messageText(message.Content))
			continue
		}
		role := message.Role
		if role != "assistant" {
			role = "user"
		}
		messages = append(messages, map[string]any{"role": role, "content": messageText(message.Content)})
	}
	if request.PromptCacheEnabled && hasCacheBreakpoint(request, "stable_history") && len(messages) > 0 {
		stableIndex := len(messages) - 1
		messages[stableIndex]["content"] = []map[string]any{{
			"type":          "text",
			"text":          messages[stableIndex]["content"],
			"cache_control": anthropicCacheControl(request.PromptCacheTTL),
		}}
	}
	maxTokens := 1024
	if request.MaxTokens != nil && *request.MaxTokens > 0 {
		maxTokens = *request.MaxTokens
	}
	body := map[string]any{
		"model":      request.ModelRef,
		"max_tokens": maxTokens,
		"messages":   messages,
	}
	if len(systemParts) > 0 {
		systemText := strings.Join(systemParts, "\n\n")
		if request.PromptCacheEnabled && (len(request.PromptCacheBreakpoints) == 0 || hasCacheBreakpoint(request, "system")) {
			body["system"] = []map[string]any{{
				"type":          "text",
				"text":          systemText,
				"cache_control": anthropicCacheControl(request.PromptCacheTTL),
			}}
		} else {
			body["system"] = systemText
		}
	}
	if request.Temperature != nil {
		body["temperature"] = *request.Temperature
	}
	if request.TopP != nil {
		body["top_p"] = *request.TopP
	}
	if request.Stop != nil {
		body["stop_sequences"] = request.Stop
	}
	if request.AdaptiveEffort != "" {
		body["output_config"] = map[string]any{"effort": request.AdaptiveEffort}
	}
	if tools := anthropicToolDefs(request.Tools); len(tools) > 0 {
		if request.PromptCacheEnabled && hasCacheBreakpoint(request, "tools") {
			tools[len(tools)-1]["cache_control"] = anthropicCacheControl(request.PromptCacheTTL)
		}
		body["tools"] = tools
		if choice := anthropicToolChoice(request.ToolChoice); choice != nil {
			body["tool_choice"] = choice
		}
	}
	outbound, err := jsonRequest(strings.TrimRight(request.EndpointURL, "/")+"/messages", body)
	if err != nil {
		return nil, err
	}
	outbound.Header.Set(fromCodes([]int{120, 45, 97, 112, 105, 45, 107, 101, 121}), request.SecretKey)
	outbound.Header.Set(fromCodes([]int{97, 110, 116, 104, 114, 111, 112, 105, 99, 45, 118, 101, 114, 115, 105, 111, 110}), "2023-06-01")
	return outbound, nil
}

func hasCacheBreakpoint(request byteExecuteRequest, segment string) bool {
	for _, breakpoint := range request.PromptCacheBreakpoints {
		value, _ := breakpoint["segment"].(string)
		if value == "" {
			value, _ = breakpoint["segment_kind"].(string)
		}
		if value == segment {
			return true
		}
	}
	return false
}

func anthropicCacheControl(ttl string) map[string]any {
	control := map[string]any{"type": "ephemeral"}
	if ttl == "1h" {
		control["ttl"] = "1h"
	}
	return control
}
