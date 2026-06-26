package main

import "encoding/json"

func usageNumber(value any) (float64, bool) {
	switch typed := value.(type) {
	case float64:
		return typed, true
	case float32:
		return float64(typed), true
	case int:
		return float64(typed), true
	case int64:
		return float64(typed), true
	case json.Number:
		parsed, err := typed.Float64()
		return parsed, err == nil
	default:
		return 0, false
	}
}

func sumUsageNumbers(values ...any) (float64, bool) {
	sum := 0.0
	seen := false
	for _, value := range values {
		if numeric, ok := usageNumber(value); ok {
			sum += numeric
			seen = true
		}
	}
	return sum, seen
}

func extractGenerateUsage(raw any) map[string]any {
	usage := map[string]any{}
	rawUsage, ok := raw.(map[string]any)
	if !ok {
		return usage
	}
	if prompt, ok := rawUsage["promptTokenCount"]; ok {
		usage["prompt_tokens"] = prompt
	}
	completion, hasCompletion := rawUsage["candidatesTokenCount"]
	if thoughts, ok := rawUsage["thoughtsTokenCount"]; ok {
		if billed, summed := sumUsageNumbers(rawUsage["candidatesTokenCount"], thoughts); summed {
			completion = billed
			hasCompletion = true
		}
		usage["completion_tokens_details"] = map[string]any{"reasoning_tokens": thoughts}
		usage["reasoning_tokens"] = thoughts
	}
	if hasCompletion {
		usage["completion_tokens"] = completion
	}
	if total, ok := rawUsage["totalTokenCount"]; ok {
		usage["total_tokens"] = total
	} else if total, summed := sumUsageNumbers(rawUsage["promptTokenCount"], usage["completion_tokens"]); summed {
		usage["total_tokens"] = total
	}
	if cached, ok := rawUsage["cachedContentTokenCount"]; ok {
		usage["prompt_tokens_details"] = map[string]any{"cached_tokens": cached}
		usage["cached_tokens"] = cached
	}
	return usage
}
