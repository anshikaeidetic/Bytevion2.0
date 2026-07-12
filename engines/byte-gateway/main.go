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
	"os"
	"strings"
	"time"

	byteruntime "byte-gateway/internal/private_runtime"
)

// streamIdleTimeout cancels a streaming upstream that goes quiet for too long,
// so a stalled provider can't block the forwarding goroutine indefinitely.
const streamIdleTimeout = 90 * time.Second

type byteMessage struct {
	Role    string `json:"role"`
	Content any    `json:"content"`
}

type byteExecuteRequest struct {
	EndpointURL            string           `json:"endpoint_url"`
	SecretKey              string           `json:"secret_key"`
	ModelRef               string           `json:"model_ref"`
	AdapterProfile         string           `json:"adapter_profile,omitempty"`
	Messages               []byteMessage    `json:"messages"`
	Temperature            *float64         `json:"temperature,omitempty"`
	MaxTokens              *int             `json:"max_tokens,omitempty"`
	Stream                 bool             `json:"stream,omitempty"`
	TopP                   *float64         `json:"top_p,omitempty"`
	Stop                   any              `json:"stop,omitempty"`
	ResponseFormat         map[string]any   `json:"response_format,omitempty"`
	Tools                  []any            `json:"tools,omitempty"`
	ToolChoice             any              `json:"tool_choice,omitempty"`
	Metadata               map[string]any   `json:"metadata,omitempty"`
	Prediction             any              `json:"prediction,omitempty"`
	PromptCacheKey         string           `json:"prompt_cache_key,omitempty"`
	PromptCacheRetention   string           `json:"prompt_cache_retention,omitempty"`
	PromptCacheEnabled     bool             `json:"prompt_cache_enabled,omitempty"`
	PromptCacheBreakpoints []map[string]any `json:"prompt_cache_breakpoints,omitempty"`
	PromptCacheTTL         string           `json:"prompt_cache_ttl,omitempty"`
	PromptCacheAffinity    string           `json:"prompt_cache_affinity,omitempty"`
	ReasoningEffort        string           `json:"reasoning_effort,omitempty"`
	Verbosity              string           `json:"verbosity,omitempty"`
	ThinkingBudget         *int             `json:"thinking_budget,omitempty"`
	ThinkingLevel          string           `json:"thinking_level,omitempty"`
	AdaptiveEffort         string           `json:"adaptive_effort,omitempty"`
	CachedContentName      string           `json:"cached_content_name,omitempty"`
	NativeAPISurface       string           `json:"native_api_surface,omitempty"`
	NativeOutboundURL      string           `json:"native_outbound_url,omitempty"`
	NativeRequestBody      map[string]any   `json:"native_request_body,omitempty"`
	BytePayloadTransformed bool             `json:"byte_payload_transformed,omitempty"`
}

type byteExecuteResponse struct {
	Content   string           `json:"content"`
	Usage     map[string]any   `json:"usage,omitempty"`
	Byte      map[string]any   `json:"byte,omitempty"`
	ToolCalls []map[string]any `json:"tool_calls,omitempty"`
}

func main() {
	host := flag.String("host", "127.0.0.1", "Byte Gateway host")
	port := flag.String("port", "8090", "Byte Gateway port")
	flag.Parse()

	runtime := byteruntime.Start()
	defer runtime.Shutdown()

	// Default OFF: a streaming request copies upstream bytes through verbatim and the
	// API layer parses the provider's native SSE (its tool-call reassembler reads the
	// raw events). When BYTE_GATEWAY_NORMALIZE_STREAM=1 the sidecar instead parses the
	// upstream SSE itself and re-emits normalized gateway-shape frames (text +
	// OpenAI-shape tool_calls) -- opt-in for a consumer that wants the gateway to do
	// the normalization. The flag never changes the default verbatim behaviour.
	normalizeStream := os.Getenv("BYTE_GATEWAY_NORMALIZE_STREAM") == "1"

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
	mux.HandleFunc("/byte/execute", func(w http.ResponseWriter, r *http.Request) {
		execute(w, r, normalizeStream)
	})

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

func execute(w http.ResponseWriter, r *http.Request, normalizeStream bool) {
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
	adapter := normalizeAdapter(request.AdapterProfile, request.NativeAPISurface)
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
		raw, _ := io.ReadAll(io.LimitReader(response.Body, 1<<20))
		w.Header().Set("Content-Type", response.Header.Get("Content-Type"))
		w.Header().Set("X-Byte-Upstream-Status", "1")
		w.WriteHeader(response.StatusCode)
		_, _ = w.Write(raw)
		return
	}
	if streamResponse {
		preserveNative := request.NativeAPISurface == "responses" || request.NativeAPISurface == "interactions" || request.NativeAPISurface == "messages" || request.NativeAPISurface == "generate"
		if normalizeStream && !preserveNative {
			// Opt-in: parse the upstream SSE and re-emit normalized gateway-shape
			// frames (text + OpenAI-shape tool_calls reassembled across events).
			streamNormalized(w, response.Body, adapter, streamCancel)
			return
		}
		streamPassThrough(w, response.Body, response.Header.Get("Content-Type"), streamCancel)
		return
	}
	raw, err := io.ReadAll(response.Body)
	if err != nil {
		writeJSON(w, http.StatusBadGateway, map[string]string{"error": "BYTE_ENDPOINT_TRUNCATED"})
		return
	}
	if adapter == "byte_native_responses" || adapter == "byte_native_interactions" || adapter == "byte_native_messages" || adapter == "byte_native_generate" {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(raw)
		return
	}
	content, usage, byteMeta, toolCalls := extractNativeContent(raw, adapter)
	// Only fall back to the raw body when there is no usable structured output at
	// all. A tool-only turn legitimately carries no text content, so the raw JSON
	// must not clobber the parsed tool calls.
	if content == "" && len(toolCalls) == 0 {
		content = string(raw)
	}
	writeJSON(w, http.StatusOK, byteExecuteResponse{Content: content, Usage: usage, Byte: byteMeta, ToolCalls: toolCalls})
}

// streamPassThrough forwards upstream chunks to the client with per-chunk
// flushes. Byte's Python layer already knows how to parse the upstream's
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

// streamNormalized parses the upstream SSE stream and re-emits normalized
// gateway-shape SSE frames (OpenAI delta shape with reassembled tool_calls). It
// keeps the same idle watchdog and per-frame flush as streamPassThrough so a
// stalled upstream cannot leak the goroutine. One streamExtractor instance is held
// for the whole stream so Anthropic tool-call reassembly state stays consistent.
func streamNormalized(w http.ResponseWriter, body io.Reader, adapter string, cancel context.CancelFunc) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)
	flusher, _ := w.(http.Flusher)
	var idle *time.Timer
	if cancel != nil {
		idle = time.AfterFunc(streamIdleTimeout, cancel)
		defer idle.Stop()
	}
	extractor := newStreamExtractor()
	emit := func(delta streamDelta) bool {
		if delta.Text == "" && delta.Usage == nil && delta.FinishReason == "" && len(delta.ToolCalls) == 0 {
			return true
		}
		if !writeNormalizedFrame(w, delta) {
			return false
		}
		if flusher != nil {
			flusher.Flush()
		}
		return true
	}
	buf := make([]byte, 4096)
	buffer := ""
	for {
		n, err := body.Read(buf)
		if n > 0 {
			if idle != nil {
				idle.Reset(streamIdleTimeout)
			}
			buffer += string(buf[:n])
			var payloads []string
			payloads, buffer = sseFrames(buffer)
			// Gemini streams bare JSON objects rather than data: frames; when no SSE
			// frame parsed but a complete-looking object is buffered, treat it as one.
			if len(payloads) == 0 && adapter == "byte_native_generate" {
				trimmed := strings.TrimSpace(buffer)
				if strings.HasPrefix(trimmed, "{") && strings.HasSuffix(trimmed, "}") {
					payloads = []string{trimmed}
					buffer = ""
				}
			}
			for _, raw := range payloads {
				if raw == "[DONE]" {
					continue
				}
				var payload map[string]any
				if jsonErr := json.Unmarshal([]byte(raw), &payload); jsonErr != nil {
					continue
				}
				if !emit(extractor.feed(adapter, payload)) {
					return
				}
			}
		}
		if err != nil {
			break
		}
	}
	if trimmed := strings.TrimSpace(buffer); trimmed != "" {
		var payload map[string]any
		if json.Unmarshal([]byte(trimmed), &payload) == nil {
			emit(extractor.feed(adapter, payload))
		}
	}
	_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	if flusher != nil {
		flusher.Flush()
	}
}

// writeNormalizedFrame serializes one normalized delta as a single gateway-shape
// SSE data frame (OpenAI streaming choice shape). Returns false if the write to
// the client failed so the caller can stop.
func writeNormalizedFrame(w http.ResponseWriter, delta streamDelta) bool {
	choice := map[string]any{"index": 0, "delta": map[string]any{}}
	deltaObj := choice["delta"].(map[string]any)
	if delta.Text != "" {
		deltaObj["content"] = delta.Text
	}
	if len(delta.ToolCalls) > 0 {
		deltaObj["tool_calls"] = delta.ToolCalls
	}
	if delta.FinishReason != "" {
		choice["finish_reason"] = delta.FinishReason
	} else {
		choice["finish_reason"] = nil
	}
	frame := map[string]any{"choices": []map[string]any{choice}}
	if delta.Usage != nil {
		frame["usage"] = delta.Usage
	}
	raw, err := json.Marshal(frame)
	if err != nil {
		return true
	}
	if _, werr := fmt.Fprintf(w, "data: %s\n\n", raw); werr != nil {
		return false
	}
	return true
}

func normalizeAdapter(value string, nativeSurface string) string {
	if strings.TrimSpace(nativeSurface) == "responses" {
		return "byte_native_responses"
	}
	if strings.TrimSpace(nativeSurface) == "interactions" {
		return "byte_native_interactions"
	}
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
	if request.NativeRequestBody != nil && request.NativeOutboundURL != "" {
		return buildNativeOutbound(request)
	}
	switch adapter {
	case "byte_native_responses":
		return buildResponsesOutbound(request)
	case "byte_native_messages":
		return buildMessagesOutbound(request)
	case "byte_native_generate":
		return buildGenerateOutbound(request)
	default:
		return buildChatOutbound(request)
	}
}

func buildNativeOutbound(request byteExecuteRequest) (*http.Request, error) {
	body := request.NativeRequestBody
	body["model"] = request.ModelRef
	if request.Stream {
		body["stream"] = true
	}
	outbound, err := jsonRequest(request.NativeOutboundURL, body)
	if err != nil {
		return nil, err
	}
	switch strings.TrimSpace(request.AdapterProfile) {
	case "byte_messages":
		outbound.Header.Set(fromCodes([]int{120, 45, 97, 112, 105, 45, 107, 101, 121}), request.SecretKey)
		outbound.Header.Set(fromCodes([]int{97, 110, 116, 104, 114, 111, 112, 105, 99, 45, 118, 101, 114, 115, 105, 111, 110}), "2023-06-01")
	case "byte_azure":
		outbound.Header.Set("api-key", request.SecretKey)
	case "byte_generative":
		// The API key is carried in the signed query URL produced by the API layer.
	default:
		if request.SecretKey != "" {
			outbound.Header.Set("Authorization", "Bearer "+request.SecretKey)
		}
	}
	if outbound.URL.Hostname() == "api.x.ai" && request.PromptCacheAffinity != "" {
		outbound.Header.Set("x-grok-conv-id", request.PromptCacheAffinity)
	}
	return outbound, nil
}

func buildResponsesOutbound(request byteExecuteRequest) (*http.Request, error) {
	body := request.NativeRequestBody
	if body == nil {
		body = map[string]any{
			"model": request.ModelRef,
			"input": request.Messages,
		}
	}
	body["model"] = request.ModelRef
	if request.Stream {
		body["stream"] = true
	}
	target := strings.TrimSpace(request.NativeOutboundURL)
	if target == "" {
		target = strings.TrimRight(request.EndpointURL, "/") + "/responses"
	}
	outbound, err := jsonRequest(target, body)
	if err != nil {
		return nil, err
	}
	if strings.TrimSpace(request.AdapterProfile) == "byte_azure" {
		outbound.Header.Set("api-key", request.SecretKey)
	} else if request.SecretKey != "" {
		outbound.Header.Set("Authorization", "Bearer "+request.SecretKey)
	}
	return outbound, nil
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
	if outbound.URL.Hostname() == "api.x.ai" && request.PromptCacheAffinity != "" {
		outbound.Header.Set("x-grok-conv-id", request.PromptCacheAffinity)
	}
	return outbound, nil
}

func buildGenerateOutbound(request byteExecuteRequest) (*http.Request, error) {
	contents := []map[string]any{}
	systemParts := []string{}
	for _, message := range request.Messages {
		if message.Role == "system" {
			systemParts = append(systemParts, messageText(message.Content))
			continue
		}
		role := "user"
		if message.Role == "assistant" {
			role = "model"
		}
		contents = append(contents, map[string]any{
			"role":  role,
			"parts": []map[string]string{{"text": messageText(message.Content)}},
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
	if declarations := geminiFunctionDeclarations(request.Tools); len(declarations) > 0 {
		body["tools"] = []map[string]any{{"functionDeclarations": declarations}}
		body["toolConfig"] = map[string]any{"functionCallingConfig": map[string]any{"mode": geminiToolMode(request.ToolChoice)}}
	}
	model := strings.TrimPrefix(strings.TrimSpace(request.ModelRef), "models/")
	target := strings.TrimRight(request.EndpointURL, "/") + "/models/" + url.PathEscape(model) + ":generateContent?key=" + url.QueryEscape(request.SecretKey)
	return jsonRequest(target, body)
}

func messageText(value any) string {
	if text, ok := value.(string); ok {
		return text
	}
	raw, err := json.Marshal(value)
	if err != nil {
		return ""
	}
	return string(raw)
}

// asObject narrows a decoded JSON value to an object, returning false when the
// value is absent or a different type. Used throughout the tool translators so a
// malformed entry is skipped rather than panicking.
func asObject(value any) (map[string]any, bool) {
	obj, ok := value.(map[string]any)
	return obj, ok
}

// asString returns the string form of a JSON value, with an empty string for a
// missing or non-string value. Provider names/descriptions are always strings.
func asString(value any) string {
	if text, ok := value.(string); ok {
		return text
	}
	return ""
}

// anthropicToolDefs translates the OpenAI-shape tool list into Anthropic's
// Messages tool schema ({name, description, input_schema}). It accepts a tool
// that is already in the Anthropic shape (carries input_schema) and the standard
// OpenAI {function: {name, description, parameters}} wrapper, mirroring the
// API-layer _messages_payload translation so the sidecar and the in-process path
// emit an identical request.
func anthropicToolDefs(tools []any) []map[string]any {
	converted := []map[string]any{}
	for _, raw := range tools {
		tool, ok := asObject(raw)
		if !ok {
			continue
		}
		if schema, ok := asObject(tool["input_schema"]); ok {
			entry := map[string]any{"input_schema": schema}
			if name := asString(tool["name"]); name != "" {
				entry["name"] = name
			}
			if description, ok := tool["description"]; ok {
				entry["description"] = description
			}
			converted = append(converted, entry)
			continue
		}
		fn, ok := asObject(tool["function"])
		if !ok {
			continue
		}
		name := asString(fn["name"])
		if name == "" {
			continue
		}
		schema, ok := asObject(fn["parameters"])
		if !ok {
			schema = map[string]any{"type": "object", "properties": map[string]any{}}
		}
		converted = append(converted, map[string]any{
			"name":         name,
			"description":  asString(fn["description"]),
			"input_schema": schema,
		})
	}
	return converted
}

// anthropicToolChoice maps the OpenAI tool_choice into Anthropic's tool_choice
// object, mirroring the API-layer _anthropic_tool_choice mapping: "required" ->
// any, "none" -> none, a named function -> that tool, anything else -> auto.
func anthropicToolChoice(choice any) map[string]any {
	if choice == nil {
		return nil
	}
	switch typed := choice.(type) {
	case string:
		switch typed {
		case "required":
			return map[string]any{"type": "any"}
		case "none":
			return map[string]any{"type": "none"}
		default:
			return map[string]any{"type": "auto"}
		}
	case map[string]any:
		name := ""
		if fn, ok := asObject(typed["function"]); ok {
			name = asString(fn["name"])
		}
		if name == "" {
			name = asString(typed["name"])
		}
		if name != "" {
			return map[string]any{"type": "tool", "name": name}
		}
		return map[string]any{"type": "auto"}
	default:
		return map[string]any{"type": "auto"}
	}
}

// geminiFunctionDeclarations translates the OpenAI-shape tool list into Gemini
// functionDeclarations ({name, description, parameters}). It accepts both the
// {function: {...}} wrapper and a bare {name, ...} tool, mirroring the API-layer
// _generate_payload translation.
func geminiFunctionDeclarations(tools []any) []map[string]any {
	declarations := []map[string]any{}
	for _, raw := range tools {
		tool, ok := asObject(raw)
		if !ok {
			continue
		}
		fn, ok := asObject(tool["function"])
		if !ok {
			if asString(tool["name"]) != "" {
				fn = tool
			} else {
				continue
			}
		}
		name := asString(fn["name"])
		if name == "" {
			continue
		}
		parameters, ok := asObject(fn["parameters"])
		if !ok {
			parameters = map[string]any{"type": "object", "properties": map[string]any{}}
		}
		declarations = append(declarations, map[string]any{
			"name":        name,
			"description": asString(fn["description"]),
			"parameters":  parameters,
		})
	}
	return declarations
}

// geminiToolMode maps the OpenAI tool_choice into Gemini's functionCallingConfig
// mode, mirroring the API-layer _gemini_tool_mode mapping: "required" -> ANY,
// "none" -> NONE, a named-function object -> ANY, anything else -> AUTO.
func geminiToolMode(choice any) string {
	switch typed := choice.(type) {
	case string:
		switch typed {
		case "required":
			return "ANY"
		case "none":
			return "NONE"
		}
	case map[string]any:
		return "ANY"
	}
	return "AUTO"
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

// streamDelta is the gateway's normalized shape for one streamed event: the
// incremental text, any usage carried on the frame, a terminal finish reason, and
// any tool calls that completed on the frame (already in the OpenAI tool_calls
// shape). It is the streaming counterpart of the non-stream extractor's return.
type streamDelta struct {
	Text         string
	Usage        map[string]any
	FinishReason string
	ToolCalls    []map[string]any
}

// sseFrames splits an SSE byte buffer into complete event payloads plus the
// trailing partial remainder, mirroring the API-layer _sse_payloads helper: it
// breaks on the blank-line frame separator and concatenates the data: lines
// of each complete frame. The remainder is fed back in with the next chunk.
func sseFrames(buffer string) ([]string, string) {
	frames := strings.Split(buffer, "\n\n")
	remainder := ""
	if len(frames) > 0 {
		remainder = frames[len(frames)-1]
		frames = frames[:len(frames)-1]
	}
	payloads := []string{}
	for _, frame := range frames {
		lines := []string{}
		for _, line := range strings.Split(frame, "\n") {
			line = strings.TrimRight(line, "\r")
			if strings.HasPrefix(line, "data:") {
				lines = append(lines, strings.TrimSpace(line[5:]))
			}
		}
		if len(lines) > 0 {
			payloads = append(payloads, strings.Join(lines, "\n"))
		}
	}
	return payloads, remainder
}

// streamExtractor turns an upstream SSE stream into normalized gateway deltas,
// parsing provider tool calls into the OpenAI tool_calls shape. Anthropic streams
// a tool call across content_block_start / content_block_delta (input_json_delta)
// / content_block_stop events, so the Messages path keeps a per-block id/name/
// partial-JSON map and emits the complete call on stop; Gemini and the OpenAI-
// compatible dialects are stateless. One instance is held per stream so concurrent
// streams never cross-contaminate. This mirrors the API-layer _MessagesStreamState
// / _generate_delta / _compatible_delta translators.
type streamExtractor struct {
	blocks map[int]*toolUseBlock
}

type toolUseBlock struct {
	id          string
	name        string
	partialJSON string
}

func newStreamExtractor() *streamExtractor {
	return &streamExtractor{blocks: map[int]*toolUseBlock{}}
}

// feed parses one decoded SSE payload for the given adapter into a streamDelta.
func (s *streamExtractor) feed(adapter string, payload map[string]any) streamDelta {
	switch adapter {
	case "byte_native_responses":
		return s.feedResponses(payload)
	case "byte_native_interactions":
		return feedInteractions(payload)
	case "byte_native_messages":
		return s.feedMessages(payload)
	case "byte_native_generate":
		return feedGenerate(payload)
	default:
		return feedCompatible(payload)
	}
}

func feedInteractions(payload map[string]any) streamDelta {
	eventType := asString(payload["event_type"])
	if eventType == "step.delta" {
		delta, _ := asObject(payload["delta"])
		if asString(delta["type"]) == "text" {
			return streamDelta{Text: asString(delta["text"])}
		}
	}
	if eventType == "interaction.completed" {
		interaction, _ := asObject(payload["interaction"])
		usage, _ := asObject(interaction["usage"])
		return streamDelta{Usage: usage, FinishReason: "stop"}
	}
	return streamDelta{}
}

func (s *streamExtractor) feedResponses(payload map[string]any) streamDelta {
	eventType := asString(payload["type"])
	outputIndex := intValue(payload["output_index"])
	switch eventType {
	case "response.output_text.delta":
		return streamDelta{Text: asString(payload["delta"])}
	case "response.output_item.added":
		item, _ := asObject(payload["item"])
		if asString(item["type"]) != "function_call" {
			return streamDelta{}
		}
		id := asString(item["call_id"])
		if id == "" {
			id = asString(item["id"])
		}
		if id == "" {
			id = fmt.Sprintf("call_%d", outputIndex)
		}
		block := &toolUseBlock{id: id, name: asString(item["name"]), partialJSON: asString(item["arguments"])}
		s.blocks[outputIndex] = block
		return streamDelta{ToolCalls: []map[string]any{{
			"index": outputIndex,
			"id":    block.id,
			"type":  "function",
			"function": map[string]any{
				"name": block.name, "arguments": block.partialJSON,
			},
		}}}
	case "response.function_call_arguments.delta":
		block, ok := s.blocks[outputIndex]
		if !ok {
			block = &toolUseBlock{id: asString(payload["item_id"])}
			s.blocks[outputIndex] = block
		}
		fragment := asString(payload["delta"])
		block.partialJSON += fragment
		return streamDelta{ToolCalls: []map[string]any{{
			"index": outputIndex,
			"id":    block.id,
			"type":  "function",
			"function": map[string]any{
				"name": "", "arguments": fragment,
			},
		}}}
	case "response.output_item.done":
		delete(s.blocks, outputIndex)
		return streamDelta{}
	case "response.completed":
		response, _ := asObject(payload["response"])
		usage, _ := asObject(response["usage"])
		return streamDelta{Usage: usage, FinishReason: "stop"}
	default:
		return streamDelta{}
	}
}

// feedMessages translates one Anthropic Messages SSE event, accumulating tool_use
// input fragments and emitting the completed OpenAI-shape call on block stop.
func (s *streamExtractor) feedMessages(payload map[string]any) streamDelta {
	switch asString(payload["type"]) {
	case "content_block_start":
		block, _ := asObject(payload["content_block"])
		if asString(block["type"]) == "tool_use" {
			index := intValue(payload["index"])
			id := asString(block["id"])
			if id == "" {
				id = fmt.Sprintf("call_%d", index)
			}
			s.blocks[index] = &toolUseBlock{id: id, name: asString(block["name"])}
		}
		return streamDelta{}
	case "content_block_delta":
		index := intValue(payload["index"])
		delta, _ := asObject(payload["delta"])
		if asString(delta["type"]) == "input_json_delta" {
			if block, ok := s.blocks[index]; ok {
				block.partialJSON += asString(delta["partial_json"])
				return streamDelta{}
			}
		}
		return streamDelta{Text: asString(delta["text"])}
	case "content_block_stop":
		index := intValue(payload["index"])
		block, ok := s.blocks[index]
		if !ok {
			return streamDelta{}
		}
		delete(s.blocks, index)
		arguments := block.partialJSON
		if arguments == "" {
			arguments = "{}"
		}
		return streamDelta{ToolCalls: []map[string]any{{
			"index": index,
			"id":    block.id,
			"type":  "function",
			"function": map[string]any{
				"name":      block.name,
				"arguments": arguments,
			},
		}}}
	case "message_delta":
		delta, _ := asObject(payload["delta"])
		return streamDelta{FinishReason: asString(delta["stop_reason"])}
	default:
		return streamDelta{}
	}
}

// feedGenerate translates one Gemini stream chunk. Gemini streams each
// functionCall complete within a chunk's parts[], so a ready OpenAI-shape call is
// emitted with no cross-chunk accumulation.
func feedGenerate(payload map[string]any) streamDelta {
	text, usage, _, toolCalls := extractGenerateFromPayload(payload)
	finishReason := ""
	if candidates, ok := payload["candidates"].([]any); ok && len(candidates) > 0 {
		if first, ok := asObject(candidates[0]); ok {
			finishReason = asString(first["finishReason"])
		}
	}
	return streamDelta{Text: text, Usage: usage, FinishReason: finishReason, ToolCalls: toolCalls}
}

// feedCompatible translates one OpenAI-compatible stream chunk, reading the
// incremental text and any tool_calls fragments from the delta (or message).
func feedCompatible(payload map[string]any) streamDelta {
	usage, _ := payload["usage"].(map[string]any)
	choices, ok := payload["choices"].([]any)
	if !ok || len(choices) == 0 {
		return streamDelta{Usage: usage}
	}
	first, ok := asObject(choices[0])
	if !ok {
		return streamDelta{Usage: usage}
	}
	delta, _ := asObject(first["delta"])
	message, _ := asObject(first["message"])
	text := asString(delta["content"])
	if text == "" {
		text = asString(message["content"])
	}
	toolCalls := compatibleToolCalls(delta["tool_calls"])
	if toolCalls == nil {
		toolCalls = compatibleToolCalls(message["tool_calls"])
	}
	return streamDelta{Text: text, Usage: usage, FinishReason: asString(first["finish_reason"]), ToolCalls: toolCalls}
}

// intValue coerces a decoded JSON number (always float64 from encoding/json) or a
// numeric string into an int, returning 0 for anything else. SSE block indices
// arrive as JSON numbers.
func intValue(value any) int {
	switch typed := value.(type) {
	case float64:
		return int(typed)
	case int:
		return typed
	case json.Number:
		if parsed, err := typed.Int64(); err == nil {
			return int(parsed)
		}
	}
	return 0
}

func extractContent(raw []byte) (string, map[string]any, map[string]any, []map[string]any) {
	var payload map[string]any
	if err := json.Unmarshal(raw, &payload); err != nil {
		return "", nil, nil, nil
	}
	usage, _ := payload["usage"].(map[string]any)
	byteMeta := byteMetadata(payload, usage)
	choices, ok := payload["choices"].([]any)
	if !ok || len(choices) == 0 {
		return "", usage, byteMeta, nil
	}
	first, ok := choices[0].(map[string]any)
	if !ok {
		return "", usage, byteMeta, nil
	}
	if text, ok := first["text"].(string); ok {
		return text, usage, byteMeta, nil
	}
	message, ok := first["message"].(map[string]any)
	if !ok {
		return "", usage, byteMeta, nil
	}
	content, _ := message["content"].(string)
	// The provider already speaks the OpenAI tool_calls shape, so surface the
	// well-formed entries unchanged (this is the gateway's normalized shape).
	toolCalls := compatibleToolCalls(message["tool_calls"])
	return content, usage, byteMeta, toolCalls
}

// compatibleToolCalls keeps the well-formed object entries of an OpenAI
// tool_calls array, dropping anything malformed. The OpenAI shape is already the
// gateway's normalized tool-call shape so no field translation is needed.
func compatibleToolCalls(raw any) []map[string]any {
	list, ok := raw.([]any)
	if !ok {
		return nil
	}
	calls := []map[string]any{}
	for _, entry := range list {
		if call, ok := asObject(entry); ok {
			calls = append(calls, call)
		}
	}
	if len(calls) == 0 {
		return nil
	}
	return calls
}

func extractNativeContent(raw []byte, adapter string) (string, map[string]any, map[string]any, []map[string]any) {
	switch adapter {
	case "byte_native_messages":
		return extractMessagesContent(raw)
	case "byte_native_generate":
		return extractGenerateContent(raw)
	default:
		return extractContent(raw)
	}
}

func extractMessagesContent(raw []byte) (string, map[string]any, map[string]any, []map[string]any) {
	var payload map[string]any
	if err := json.Unmarshal(raw, &payload); err != nil {
		return "", nil, nil, nil
	}
	usage, _ := payload["usage"].(map[string]any)
	parts, _ := payload["content"].([]any)
	textParts := []string{}
	toolCalls := []map[string]any{}
	for index, part := range parts {
		item, ok := part.(map[string]any)
		if !ok {
			continue
		}
		if asString(item["type"]) == "tool_use" {
			toolCalls = append(toolCalls, anthropicToolUseCall(item, index))
			continue
		}
		if text, ok := item["text"].(string); ok {
			textParts = append(textParts, text)
		}
	}
	if len(toolCalls) == 0 {
		toolCalls = nil
	}
	return strings.Join(textParts, ""), usage, byteMetadata(payload, usage), toolCalls
}

// anthropicToolUseCall normalizes a single Anthropic tool_use block into the
// gateway's OpenAI tool_calls shape ({id, type:function, function:{name,
// arguments}}), JSON-encoding the block's input object into the arguments
// string. Mirrors the API-layer _extract_tool_calls translation.
func anthropicToolUseCall(block map[string]any, index int) map[string]any {
	id := asString(block["id"])
	if id == "" {
		id = fmt.Sprintf("call_%d", index)
	}
	return map[string]any{
		"id":   id,
		"type": "function",
		"function": map[string]any{
			"name":      asString(block["name"]),
			"arguments": encodeArguments(block["input"]),
		},
	}
}

// encodeArguments JSON-encodes a tool-call argument object into the string form
// the OpenAI tool_calls shape expects. A nil/absent value becomes "{}" and an
// unmarshalable value degrades to "{}" rather than failing the whole response.
func encodeArguments(value any) string {
	if value == nil {
		return "{}"
	}
	encoded, err := json.Marshal(value)
	if err != nil {
		return "{}"
	}
	return string(encoded)
}

func extractGenerateContent(raw []byte) (string, map[string]any, map[string]any, []map[string]any) {
	var payload map[string]any
	if err := json.Unmarshal(raw, &payload); err != nil {
		return "", nil, nil, nil
	}
	return extractGenerateFromPayload(payload)
}

// extractGenerateFromPayload parses an already-decoded Gemini payload into the
// gateway shape. Shared by the non-stream extractor and the streaming extractor
// so both translate functionCall parts identically.
func extractGenerateFromPayload(payload map[string]any) (string, map[string]any, map[string]any, []map[string]any) {
	usage := extractGenerateUsage(payload["usageMetadata"])
	candidates, _ := payload["candidates"].([]any)
	textParts := []string{}
	toolCalls := []map[string]any{}
	if len(candidates) > 0 {
		first, _ := candidates[0].(map[string]any)
		content, _ := first["content"].(map[string]any)
		parts, _ := content["parts"].([]any)
		for index, part := range parts {
			item, ok := part.(map[string]any)
			if !ok {
				continue
			}
			if fc, ok := asObject(item["functionCall"]); ok {
				toolCalls = append(toolCalls, geminiFunctionCall(fc, index))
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
	if len(toolCalls) == 0 {
		toolCalls = nil
	}
	return strings.Join(textParts, ""), usage, byteMetadata(payload, usage), toolCalls
}

// geminiFunctionCall normalizes a single Gemini functionCall part into the
// gateway's OpenAI tool_calls shape, JSON-encoding the call's args object into
// the arguments string. Mirrors the API-layer _extract_tool_calls translation.
func geminiFunctionCall(fc map[string]any, index int) map[string]any {
	return map[string]any{
		"id":   fmt.Sprintf("call_%d", index),
		"type": "function",
		"function": map[string]any{
			"name":      asString(fc["name"]),
			"arguments": encodeArguments(fc["args"]),
		},
	}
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
