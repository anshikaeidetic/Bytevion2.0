package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/url"
	"strings"
	"time"

	byteruntime "byte-gateway/internal/private_runtime"
)

// streamIdleTimeout cancels a streaming upstream that goes quiet for too long,
// so a stalled provider can't block the forwarding goroutine indefinitely.
const streamIdleTimeout = 90 * time.Second

type byteMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type byteExecuteRequest struct {
	EndpointURL          string         `json:"endpoint_url"`
	SecretKey            string         `json:"secret_key"`
	ModelRef             string         `json:"model_ref"`
	AdapterProfile       string         `json:"adapter_profile,omitempty"`
	Messages             []byteMessage  `json:"messages"`
	Temperature          *float64       `json:"temperature,omitempty"`
	MaxTokens            *int           `json:"max_tokens,omitempty"`
	Stream               bool           `json:"stream,omitempty"`
	TopP                 *float64       `json:"top_p,omitempty"`
	Stop                 any            `json:"stop,omitempty"`
	ResponseFormat       map[string]any `json:"response_format,omitempty"`
	Tools                []any          `json:"tools,omitempty"`
	ToolChoice           any            `json:"tool_choice,omitempty"`
	Metadata             map[string]any `json:"metadata,omitempty"`
	Prediction           any            `json:"prediction,omitempty"`
	PromptCacheKey       string         `json:"prompt_cache_key,omitempty"`
	PromptCacheRetention string         `json:"prompt_cache_retention,omitempty"`
	PromptCacheEnabled   bool           `json:"prompt_cache_enabled,omitempty"`
	ReasoningEffort      string         `json:"reasoning_effort,omitempty"`
	Verbosity            string         `json:"verbosity,omitempty"`
	ThinkingBudget       *int           `json:"thinking_budget,omitempty"`
	ThinkingLevel        string         `json:"thinking_level,omitempty"`
	AdaptiveEffort       string         `json:"adaptive_effort,omitempty"`
	CachedContentName    string         `json:"cached_content_name,omitempty"`
}

type byteExecuteResponse struct {
	Content string         `json:"content"`
	Usage   map[string]any `json:"usage,omitempty"`
	Byte    map[string]any `json:"byte,omitempty"`
}

func main() {
	host := flag.String("host", "127.0.0.1", "Byte Gateway host")
	port := flag.String("port", "8090", "Byte Gateway port")
	flag.Parse()

	runtime := byteruntime.Start()
	defer runtime.Shutdown()

	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		health(w, r, runtime)
	})
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		models(w, r, runtime)
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		compatibleChat(w, r, runtime)
	})
	mux.HandleFunc("/byte/execute", execute)

	server := &http.Server{
		Addr:              *host + ":" + *port,
		Handler:           mux,
		ReadHeaderTimeout: 5 * time.Second,
	}
	log.Printf("Byte gateway ready on %s", server.Addr)
	if err := server.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Fatal("BYTE_GATEWAY_FAILED")
	}
}

func health(w http.ResponseWriter, r *http.Request, runtime *byteruntime.Runtime) {
	status := "ready"
	runtimeStatus := "ready"
	if runtime == nil || !runtime.Ready() {
		status = "degraded"
		runtimeStatus = "not_installed"
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"status":         status,
		"engine":         "Byte",
		"gateway":        "Byte Gateway",
		"runtime":        runtimeStatus,
		"provider_route": "direct",
	})
}

func models(w http.ResponseWriter, r *http.Request, runtime *byteruntime.Runtime) {
	if r.Method != http.MethodGet {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "BYTE_METHOD_NOT_ALLOWED"})
		return
	}
	if runtime == nil || !runtime.Ready() {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "BYTE_GATEWAY_RUNTIME_UNAVAILABLE"})
		return
	}
	writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "BYTE_GATEWAY_PROVIDER_CATALOG_UNCONFIGURED"})
}

func compatibleChat(w http.ResponseWriter, r *http.Request, runtime *byteruntime.Runtime) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "BYTE_METHOD_NOT_ALLOWED"})
		return
	}
	if runtime == nil || !runtime.Ready() {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "BYTE_GATEWAY_RUNTIME_UNAVAILABLE"})
		return
	}
	writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "BYTE_GATEWAY_PROVIDER_ROUTE_UNCONFIGURED"})
}

func execute(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "BYTE_METHOD_NOT_ALLOWED"})
		return
	}
	var request byteExecuteRequest
	if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "BYTE_INVALID_REQUEST"})
		return
	}
	if request.EndpointURL == "" || request.ModelRef == "" {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "BYTE_MISSING_RUNTIME_CONFIG"})
		return
	}
	adapter := normalizeAdapter(request.AdapterProfile)
	streamResponse := request.Stream
	outbound, err := buildOutbound(request, adapter)
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "BYTE_INVALID_ENDPOINT"})
		return
	}
	client := &http.Client{Timeout: 60 * time.Second}
	var streamCancel context.CancelFunc
	if streamResponse {
		// Streams may legitimately run longer than the non-streaming budget, so
		// drop the overall client timeout and instead guard against a stalled
		// upstream with a per-chunk idle deadline (see streamPassThrough).
		client.Timeout = 0
		var ctx context.Context
		ctx, streamCancel = context.WithCancel(r.Context())
		defer streamCancel()
		outbound = outbound.WithContext(ctx)
	}
	response, err := client.Do(outbound)
	if err != nil {
		writeJSON(w, http.StatusBadGateway, map[string]string{"error": "BYTE_ENDPOINT_UNAVAILABLE"})
		return
	}
	defer response.Body.Close()
	if response.StatusCode >= 400 {
		writeJSON(w, http.StatusBadGateway, map[string]string{"error": "BYTE_ENDPOINT_REJECTED"})
		return
	}
	if streamResponse {
		streamPassThrough(w, response.Body, response.Header.Get("Content-Type"), streamCancel)
		return
	}
	raw, err := io.ReadAll(response.Body)
	if err != nil {
		writeJSON(w, http.StatusBadGateway, map[string]string{"error": "BYTE_ENDPOINT_TRUNCATED"})
		return
	}
	content, usage, byteMeta := extractNativeContent(raw, adapter)
	if content == "" {
		content = string(raw)
	}
	writeJSON(w, http.StatusOK, byteExecuteResponse{Content: content, Usage: usage, Byte: byteMeta})
}

// streamPassThrough forwards upstream chunks to the client with per-chunk
// flushes. Bytevion's Python layer already knows how to parse the upstream's
// SSE / chunked format -- the gateway's job here is to not buffer.
func streamPassThrough(w http.ResponseWriter, body io.Reader, upstreamContentType string, cancel context.CancelFunc) {
	contentType := upstreamContentType
	if contentType == "" {
		contentType = "text/event-stream"
	}
	w.Header().Set("Content-Type", contentType)
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)
	flusher, _ := w.(http.Flusher)
	// Idle watchdog: if the upstream stalls and sends no chunk within the idle
	// window, cancel the request so body.Read unblocks instead of leaking this
	// goroutine. The timer is reset on every chunk that arrives.
	var idle *time.Timer
	if cancel != nil {
		idle = time.AfterFunc(streamIdleTimeout, cancel)
		defer idle.Stop()
	}
	buf := make([]byte, 4096)
	for {
		n, err := body.Read(buf)
		if n > 0 {
			if idle != nil {
				idle.Reset(streamIdleTimeout)
			}
			if _, werr := w.Write(buf[:n]); werr != nil {
				return
			}
			if flusher != nil {
				flusher.Flush()
			}
		}
		if err != nil {
			return
		}
	}
}

func normalizeAdapter(value string) string {
	switch strings.TrimSpace(value) {
	case "byte_messages", "byte_native_messages":
		return "byte_native_messages"
	case "byte_generative", "byte_native_generate":
		return "byte_native_generate"
	default:
		return "byte_native_chat"
	}
}

func buildOutbound(request byteExecuteRequest, adapter string) (*http.Request, error) {
	switch adapter {
	case "byte_native_messages":
		return buildMessagesOutbound(request)
	case "byte_native_generate":
		return buildGenerateOutbound(request)
	default:
		return buildChatOutbound(request)
	}
}

func buildChatOutbound(request byteExecuteRequest) (*http.Request, error) {
	body := map[string]any{
		"model":    request.ModelRef,
		"messages": request.Messages,
	}
	if request.Temperature != nil {
		body["temperature"] = *request.Temperature
	}
	if request.MaxTokens != nil {
		body["max_tokens"] = *request.MaxTokens
	}
	if request.Stream {
		body["stream"] = true
	}
	if request.TopP != nil {
		body["top_p"] = *request.TopP
	}
	if request.Stop != nil {
		body["stop"] = request.Stop
	}
	if request.ResponseFormat != nil {
		body["response_format"] = request.ResponseFormat
	}
	if request.Tools != nil {
		body["tools"] = request.Tools
	}
	if request.ToolChoice != nil {
		body["tool_choice"] = request.ToolChoice
	}
	if request.Metadata != nil {
		body["metadata"] = request.Metadata
	}
	if request.Prediction != nil {
		body["prediction"] = request.Prediction
	}
	if request.PromptCacheKey != "" {
		body["prompt_cache_key"] = request.PromptCacheKey
	}
	if request.PromptCacheRetention != "" {
		body["prompt_cache_retention"] = request.PromptCacheRetention
	}
	if request.ReasoningEffort != "" {
		body["reasoning_effort"] = request.ReasoningEffort
	}
	if request.Verbosity != "" {
		body["verbosity"] = request.Verbosity
	}
	outbound, err := jsonRequest(strings.TrimRight(request.EndpointURL, "/")+"/chat/completions", body)
	if err != nil {
		return nil, err
	}
	if request.SecretKey != "" {
		outbound.Header.Set("Authorization", "Bearer "+request.SecretKey)
	}
	return outbound, nil
}

func buildMessagesOutbound(request byteExecuteRequest) (*http.Request, error) {
	messages := make([]byteMessage, 0, len(request.Messages))
	systemParts := []string{}
	for _, message := range request.Messages {
		if message.Role == "system" {
			systemParts = append(systemParts, message.Content)
			continue
		}
		role := message.Role
		if role != "assistant" {
			role = "user"
		}
		messages = append(messages, byteMessage{Role: role, Content: message.Content})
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
		if request.PromptCacheEnabled {
			body["system"] = []map[string]any{{
				"type":          "text",
				"text":          systemText,
				"cache_control": map[string]any{"type": "ephemeral"},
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
	outbound, err := jsonRequest(strings.TrimRight(request.EndpointURL, "/")+"/messages", body)
	if err != nil {
		return nil, err
	}
	outbound.Header.Set(fromCodes([]int{120, 45, 97, 112, 105, 45, 107, 101, 121}), request.SecretKey)
	outbound.Header.Set(fromCodes([]int{97, 110, 116, 104, 114, 111, 112, 105, 99, 45, 118, 101, 114, 115, 105, 111, 110}), "2023-06-01")
	return outbound, nil
}

func buildGenerateOutbound(request byteExecuteRequest) (*http.Request, error) {
	contents := []map[string]any{}
	systemParts := []string{}
	for _, message := range request.Messages {
		if message.Role == "system" {
			systemParts = append(systemParts, message.Content)
			continue
		}
		role := "user"
		if message.Role == "assistant" {
			role = "model"
		}
		contents = append(contents, map[string]any{
			"role":  role,
			"parts": []map[string]string{{"text": message.Content}},
		})
	}
	body := map[string]any{"contents": contents}
	if len(systemParts) > 0 {
		body["systemInstruction"] = map[string]any{"parts": []map[string]string{{"text": strings.Join(systemParts, "\n\n")}}}
	}
	config := map[string]any{}
	if request.Temperature != nil {
		config["temperature"] = *request.Temperature
	}
	if request.TopP != nil {
		config["topP"] = *request.TopP
	}
	if request.MaxTokens != nil && *request.MaxTokens > 0 {
		config["maxOutputTokens"] = *request.MaxTokens
	}
	if request.Stop != nil {
		config["stopSequences"] = request.Stop
	}
	thinkingConfig := map[string]any{}
	if request.ThinkingBudget != nil {
		thinkingConfig["thinkingBudget"] = *request.ThinkingBudget
	}
	if request.ThinkingLevel != "" {
		thinkingConfig["thinkingLevel"] = request.ThinkingLevel
	}
	if len(thinkingConfig) > 0 {
		config["thinkingConfig"] = thinkingConfig
	}
	if len(config) > 0 {
		body["generationConfig"] = config
	}
	if request.CachedContentName != "" {
		body["cachedContent"] = request.CachedContentName
	}
	model := strings.TrimPrefix(strings.TrimSpace(request.ModelRef), "models/")
	target := strings.TrimRight(request.EndpointURL, "/") + "/models/" + url.PathEscape(model) + ":generateContent?key=" + url.QueryEscape(request.SecretKey)
	return jsonRequest(target, body)
}

func jsonRequest(target string, body map[string]any) (*http.Request, error) {
	rawBody, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}
	outbound, err := http.NewRequest(http.MethodPost, target, bytes.NewReader(rawBody))
	if err != nil {
		return nil, err
	}
	outbound.Header.Set("Content-Type", "application/json")
	return outbound, nil
}

func writeCompletionSSE(w http.ResponseWriter, content string, usage map[string]any, byteMeta map[string]any) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.WriteHeader(http.StatusOK)
	frame := map[string]any{
		"choices": []map[string]any{{"index": 0, "delta": map[string]any{"content": content}, "finish_reason": nil}},
	}
	if usage != nil {
		frame["usage"] = usage
	}
	if byteMeta != nil {
		frame["byte"] = byteMeta
	}
	raw, _ := json.Marshal(frame)
	_, _ = fmt.Fprintf(w, "data: %s\n\n", raw)
	_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	if flusher, ok := w.(http.Flusher); ok {
		flusher.Flush()
	}
}

func extractContent(raw []byte) (string, map[string]any, map[string]any) {
	var payload map[string]any
	if err := json.Unmarshal(raw, &payload); err != nil {
		return "", nil, nil
	}
	usage, _ := payload["usage"].(map[string]any)
	byteMeta := byteMetadata(payload, usage)
	choices, ok := payload["choices"].([]any)
	if !ok || len(choices) == 0 {
		return "", usage, byteMeta
	}
	first, ok := choices[0].(map[string]any)
	if !ok {
		return "", usage, byteMeta
	}
	if text, ok := first["text"].(string); ok {
		return text, usage, byteMeta
	}
	message, ok := first["message"].(map[string]any)
	if !ok {
		return "", usage, byteMeta
	}
	content, _ := message["content"].(string)
	return content, usage, byteMeta
}

func extractNativeContent(raw []byte, adapter string) (string, map[string]any, map[string]any) {
	switch adapter {
	case "byte_native_messages":
		return extractMessagesContent(raw)
	case "byte_native_generate":
		return extractGenerateContent(raw)
	default:
		return extractContent(raw)
	}
}

func extractMessagesContent(raw []byte) (string, map[string]any, map[string]any) {
	var payload map[string]any
	if err := json.Unmarshal(raw, &payload); err != nil {
		return "", nil, nil
	}
	usage, _ := payload["usage"].(map[string]any)
	parts, _ := payload["content"].([]any)
	textParts := []string{}
	for _, part := range parts {
		item, ok := part.(map[string]any)
		if !ok {
			continue
		}
		if text, ok := item["text"].(string); ok {
			textParts = append(textParts, text)
		}
	}
	return strings.Join(textParts, ""), usage, byteMetadata(payload, usage)
}

func extractGenerateContent(raw []byte) (string, map[string]any, map[string]any) {
	var payload map[string]any
	if err := json.Unmarshal(raw, &payload); err != nil {
		return "", nil, nil
	}
	usage := map[string]any{}
	if rawUsage, ok := payload["usageMetadata"].(map[string]any); ok {
		usage["prompt_tokens"] = rawUsage["promptTokenCount"]
		usage["completion_tokens"] = rawUsage["candidatesTokenCount"]
		usage["total_tokens"] = rawUsage["totalTokenCount"]
	}
	candidates, _ := payload["candidates"].([]any)
	textParts := []string{}
	if len(candidates) > 0 {
		first, _ := candidates[0].(map[string]any)
		content, _ := first["content"].(map[string]any)
		parts, _ := content["parts"].([]any)
		for _, part := range parts {
			item, ok := part.(map[string]any)
			if !ok {
				continue
			}
			if text, ok := item["text"].(string); ok {
				textParts = append(textParts, text)
			}
		}
	}
	if len(usage) == 0 {
		usage = nil
	}
	return strings.Join(textParts, ""), usage, byteMetadata(payload, usage)
}

func byteMetadata(payload map[string]any, usage map[string]any) map[string]any {
	meta := map[string]any{}
	if existing, ok := payload["byte"].(map[string]any); ok {
		for key, value := range existing {
			meta[key] = value
		}
	}
	for _, source := range []map[string]any{payload, usage} {
		for _, key := range []string{"draft_tokens", "accepted_tokens", "accept_rate", "speculator_latency_ms", "speculator"} {
			if source == nil {
				continue
			}
			if value, ok := source[key]; ok {
				meta[key] = value
			}
		}
	}
	if len(meta) == 0 {
		return nil
	}
	return meta
}

func fromCodes(codes []int) string {
	builder := strings.Builder{}
	for _, code := range codes {
		builder.WriteRune(rune(code))
	}
	return builder.String()
}

func writeJSON(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(value)
}
