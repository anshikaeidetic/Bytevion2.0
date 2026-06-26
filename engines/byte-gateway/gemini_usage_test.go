package main

import "testing"

func TestExtractGenerateContentAccountsThoughtsAndCachedContent(t *testing.T) {
	_, usage, _, _ := extractGenerateContent([]byte(`{"candidates":[{"content":{"parts":[{"text":"ok"}]}}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":20,"thoughtsTokenCount":7,"totalTokenCount":37,"cachedContentTokenCount":4}}`))
	if usage["prompt_tokens"].(float64) != 10 || usage["completion_tokens"].(float64) != 27 || usage["total_tokens"].(float64) != 37 {
		t.Fatalf("usage token counts mismatch: %#v", usage)
	}
	completionDetails, ok := usage["completion_tokens_details"].(map[string]any)
	if !ok || completionDetails["reasoning_tokens"].(float64) != 7 {
		t.Fatalf("reasoning token details missing: %#v", usage)
	}
	promptDetails, ok := usage["prompt_tokens_details"].(map[string]any)
	if !ok || promptDetails["cached_tokens"].(float64) != 4 {
		t.Fatalf("cached token details missing: %#v", usage)
	}
	if usage["reasoning_tokens"].(float64) != 7 || usage["cached_tokens"].(float64) != 4 {
		t.Fatalf("Byte usage aliases missing: %#v", usage)
	}
}
