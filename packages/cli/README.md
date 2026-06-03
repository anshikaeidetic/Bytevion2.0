# @bytevion/cli

Drive the Byte optimization gateway from the terminal: connect a provider, mint a Byte key, wire your coding tools, and read the savings without leaving the shell.

```bash
npm i -g @bytevion/cli      # Node 20 or newer
byte                        # interactive home menu
byte setup                  # guided setup: sign in, provider, key, tool
```

The binary is published as both `byte` and `bytevion`.

## Quickstart

```bash
byte login                                                  # approve the device in your browser
byte providers add --provider deepseek --api-key sk-...     # or run `byte setup`
byte keys create my-key --preset lowest_latency
byte connect                                                # detect installed tools and wire them in one pass
byte run "hello from byte"
byte usage
```

## Commands

| Command | What it does |
|---|---|
| `byte` | Interactive home menu (run with no arguments in a terminal) |
| `byte setup` (aliases `init`, `onboard`) | Guided wizard: sign in, connect provider, create key, wire a tool |
| `byte connect` | Auto-detect installed tools, wire every one that supports it, then smoke-test the gateway |
| `byte login` / `logout` / `whoami` | Device-code sign in, sign out, and identity |
| `byte providers add\|list\|rotate\|test\|compare` | Manage upstream provider keys (bring your own key) and toggle direct-vs-Byte compare per model |
| `byte keys create\|list\|rotate\|revoke` | Manage Byte API keys (optional per-key `--preset`) |
| `byte opt show\|set\|preset` | Inspect and tune optimizations |
| `byte integrate <tool>` | Wire one coding tool or SDK (`--list` to see all, `--write` to apply) |
| `byte sync` | Re-apply the current key and model to every wired tool after a rotate or model switch |
| `byte run "<prompt>"` | One-off prompt through the gateway |
| `byte compare "<prompt>"` | Run direct vs Byte and compare cost, latency, and quality |
| `byte metrics <request-id>` | Full cost, latency, and quality breakdown for one request |
| `byte usage` / `byte stats` | Usage and savings |
| `byte dash` (aliases `monitor`, `top`) | Live terminal dashboard |
| `byte env` | Print shell exports for an SDK or tool |
| `byte doctor` | Connectivity, auth, provider, and gateway health |
| `byte batch submit\|list\|poll` | Offline, cost-optimized batch jobs |
| `byte mcp add\|list\|remove\|test` | Register and manage Byte-hosted MCP servers |
| `byte sessions` | List and revoke terminal sessions; `clear-memory` clears stored session memory |

Every command accepts `--json` for machine output and `--profile <name>` for multiple workspaces.

## Providers (presets)

`byte providers add --provider <id> --api-key <key>` infers the base URL and the gateway mode from the id.

One-click (bearer key): `openai`, `anthropic`, `deepseek`, `gemini`, `xai`, `groq`, `mistral`,
`mistral-codestral`, `openrouter`, `together`, `fireworks`, `perplexity`, `cerebras`, `sambanova`,
`deepinfra`, `moonshot`, `zhipu`, `qwen`, `nebius`, `hyperbolic`, `novita`, `anyscale`, `octoai`,
`baseten`, `lambda`, `nvidia-nim`, `github-models`, `writer`, `ai21`, `friendli`, `featherless`,
`targon`, `inference-net`, `nscale`.

Embeddings: `voyage`, `jina`. Local, no key needed: `ollama`, `lmstudio`, `vllm`.

Advanced (need a deployment URL or non-bearer auth): `azure`, `bedrock`, `vertex`, `cohere`,
`cloudflare-workers-ai`, `databricks`, `lepton`.

For anything else that speaks the OpenAI-compatible shape, use `custom` with `--provider-base-url`.

## Tools you can wire (`byte integrate`, `byte connect`)

Byte wires dozens of coding tools, agents, and SDKs. Run `byte integrate --list` for the full
catalog and per-tool readiness. Common targets: Claude Code, Codex CLI, opencode, Cursor, Cline,
Aider, Continue, Roo Code, Windsurf, Zed, Goose, Kilo Code, Open Interpreter, Tabby, Cody, GitHub
Copilot (BYOK) and Copilot CLI, Qwen Code, Kimi CLI, Gemini CLI, Plandex, Amazon Q, JetBrains AI,
LiteLLM proxy, and the OpenAI and Anthropic SDKs.

`byte integrate <tool> --write` writes the tool's config and keeps a timestamped backup of the prior
file. `byte connect` runs this across every detected tool at once. Optimization presets are
`balanced`, `max_savings`, `lowest_latency`, `reliability_first`, and `maximum` (`byte integrate`
accepts all but `maximum`).

## Environment

`BYTE_TOKEN` (control-plane token, for CI), `BYTE_API_KEY` (gateway key), `BYTE_PROVIDER_KEY`
(provider key for non-interactive `providers add`), `BYTE_PROFILE`, `BYTE_BASE_URL`, `BYTE_HOME`
(credential and config directory, default `~/.byte`), `BYTE_NO_MENU=1` (disable the home menu),
`BYTE_PLAIN` / `BYTE_TUI` (rendering), `NO_COLOR`, and `CI`.

Credentials are written to `$BYTE_HOME/credentials.json` with `0600` permissions. `BYTE_TOKEN` and
`BYTE_API_KEY` override the on-disk store.

## Exit codes

`0` ok, `2` usage, `3` auth, `4` not configured, `5` offline, `6` upstream.
