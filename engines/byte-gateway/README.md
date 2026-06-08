# Byte gateway sidecar

A small Go service that the API uses as the outbound leg for provider calls. Its single job is to forward a request to an upstream endpoint and stream the response straight back without buffering. Retries, provider fallback, and circuit-breaking live in the API layer, not here; the sidecar stays deliberately thin.

It listens on `127.0.0.1:8090` by default (`-host`, `-port`). On a successful start it logs that the gateway is ready; on a bind failure it logs `BYTE_GATEWAY_FAILED` and exits.

## Routes

| Route | Method | Behavior |
|---|---|---|
| `/health` | any | Reports readiness as JSON. The API polls this to supervise the sidecar. |
| `/byte/execute` | POST | The working path. Forwards one request to the upstream endpoint named in the body. |
| `/v1/models` | GET | Reserved for a future catalog. Returns 503 in this build. |
| `/v1/chat/completions` | POST | Reserved for a future passthrough. Returns 503 in this build. |

## `/byte/execute`

The handler is driven entirely by the request body, not by stored configuration. The body carries the upstream endpoint URL, the endpoint secret, the model reference, the adapter profile, the messages, and the sampling parameters. `normalizeAdapter` selects one of three outbound shapes:

- `byte_native_chat` (default): the chat-completions shape.
- `byte_native_messages`: the messages shape.
- `byte_native_generate`: the generate-content shape.

When `stream` is set, the sidecar copies upstream bytes through with a per-chunk flush and the server-sent-event headers, and an idle watchdog (90 seconds, reset on every chunk) cancels a stalled upstream. The API parses the stream; the sidecar's contract is to not buffer it. Non-streaming requests use a 60-second timeout and return the extracted content plus token usage.

Tool calls are carried end to end. On the request leg, `tools` and `tool_choice` (OpenAI shape) are translated into each provider's native shape: Anthropic's `{name, description, input_schema}` plus a `tool_choice` object, and Gemini's `functionDeclarations` plus a `functionCallingConfig` mode. On the non-streaming response leg, Anthropic `tool_use` blocks and Gemini `functionCall` parts are normalized into the OpenAI `tool_calls` shape and returned in a `tool_calls` field alongside `content`. A request that carries no tools produces a byte-for-byte unchanged payload.

When `BYTE_GATEWAY_NORMALIZE_STREAM=1` (default off), a streaming request is parsed by the sidecar and re-emitted as normalized gateway-shape SSE frames (the OpenAI streaming-delta shape with reassembled `tool_calls`) instead of being copied through verbatim. This is opt-in for a consumer that wants the sidecar to do the normalization; the default keeps the verbatim pass-through the API layer parses today.

Errors map to `BYTE_*` codes: a missing endpoint or model reference is a 400, a bad request body is a 400, a dial failure is a 502, an upstream rejection is a 502, and a truncated read is a 502.

The richer adapter-profile set (`byte_auto`, `byte_compatible`, `byte_reasoning`, `byte_messages`, `byte_generative`, `byte_private`) is resolved in the API before the payload reaches the sidecar, so the sidecar only needs the three outbound shapes above.

## Building

```
go build -o byte-gateway .
```

`npm run build:gateway` wraps this for Windows PowerShell and produces `byte-gateway.exe`. The API image build compiles a static Linux binary in a separate stage. The compiled binary is not committed; it is git-ignored and built on demand.

## How the API drives it

The API reads these settings (see `apps/api/byte_api/config.py`):

- `BYTE_GATEWAY_URL` (default `http://127.0.0.1:8090`): the base the API probes and calls.
- `BYTE_GATEWAY_BIN`: the binary path the API supervises.
- `BYTE_GATEWAY_HOST`, `BYTE_GATEWAY_PORT`: the address the supervised binary binds.
- `BYTE_SUPERVISE_GATEWAY` (default `1`): whether the API starts and stops the sidecar itself.

When supervision is on and the binary exists, the API starts the sidecar, checks `/health`, and reports its state (`ready`, `unavailable`, `unconfigured`, or `not_installed`) through `/api/v1/health`.
