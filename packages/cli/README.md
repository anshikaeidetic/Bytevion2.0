# @bytevion/cli — Byte from your terminal

Control the Byte LLM-optimization gateway from the command line: connect a provider, mint a
Byte key, wire your coding tool, and watch the savings — without leaving the terminal.

```bash
npm i -g @bytevion/cli      # Node >= 20.12
byte                        # interactive home menu
byte setup                  # guided setup (sign in → provider → key → tool)
```

## Quickstart

```bash
byte login                  # approve the device in your browser
byte providers add --provider deepseek --api-key sk-...   # or run `byte setup`
byte keys create my-key --preset lowest_latency
byte integrate opencode --write
byte run "hello from byte"
byte usage
```

## Commands

| Command | What it does |
|---|---|
| `byte` | Interactive home menu (run with no arguments in a terminal) |
| `byte setup` (alias `init`) | Guided wizard: sign in → connect provider → create key → wire a tool |
| `byte login` / `logout` / `whoami` | Device-code sign in / out / identity |
| `byte providers add\|list\|rotate\|test` | Manage upstream provider keys (BYOK) |
| `byte keys create\|list\|rotate\|revoke` | Manage Byte API keys (optional per-key `--preset`) |
| `byte opt show\|set\|preset` | Inspect / tune optimizations |
| `byte integrate <tool>` | Wire a coding harness or SDK (`--list` to see all, `--write` to apply) |
| `byte run "<prompt>"` | One-off prompt through the gateway |
| `byte compare "<prompt>"` | Run direct vs Byte and compare cost, latency, quality |
| `byte usage` / `byte stats` | Usage and savings |
| `byte env` | Print shell exports for an SDK/tool |
| `byte doctor` | Connectivity / auth / provider / gateway health |
| `byte batch submit\|list\|poll` | Offline, cost-optimized batch jobs |
| `byte sessions` | List / revoke terminal sessions |

## Providers (presets)

`byte providers add --provider <id> --api-key <key>` — base URL and gateway mode are inferred:

`openai`, `anthropic`, `deepseek`, `gemini`, `xai`, `groq`, `mistral`, `openrouter`, `together`,
`fireworks`, `perplexity`, `cerebras`, `sambanova`, `deepinfra`, `moonshot`, `zhipu`, `qwen`,
`nebius`, `hyperbolic`, `novita`, plus `custom` (`--provider-base-url`). Azure / Bedrock / Vertex /
Cohere are advanced (need a deployment URL / SigV4 / OAuth2) — use `--provider-base-url` / the dashboard.

## Tools you can wire (`byte integrate`)

Claude Code, Codex CLI, opencode, Cursor, Cline, Aider, Continue, Roo Code, Windsurf, Zed, Goose,
Kilo Code, Open Interpreter, Tabby, Cody, GitHub Copilot (BYOK) + Copilot CLI, Qwen Code, Kimi CLI,
Gemini CLI, and the OpenAI / Anthropic SDKs.

## Environment

`BYTE_TOKEN` (control-plane token, for CI) · `BYTE_API_KEY` (gateway key) · `BYTE_PROFILE` ·
`BYTE_BASE_URL` · `BYTE_HOME` · `BYTE_NO_MENU=1` (disable the home menu) · `NO_COLOR` · `CI`.

Every command accepts `--json` for machine output and `--profile <name>` for multiple workspaces.

## Exit codes

`0` ok · `2` usage · `3` auth · `4` not configured · `5` offline · `6` upstream.
