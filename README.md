# >Byte_

`>Byte_` is a self-hosted control plane that sits in front of the model providers you already pay for and lowers their cost, latency, and quality loss at runtime. It does not host or replace a provider. It routes traffic to your provider keys, applies a set of optimization actions on the request path, and reports the signed cost, latency, and quality difference against a direct baseline for every request.

One rule shapes the whole system: Byte does not report a win it has not measured. When the evidence is missing, a request resolves to `needs_setup`, `needs_calibration`, `no_opportunity`, or `unavailable` rather than a synthetic number. The dashboard, the request log, and the API all carry that signal through.

## What you get

- A drop-in gateway that speaks the common chat, messages, and completion shapes, so existing application code and coding tools point at Byte without rewrites.
- A control plane for connecting providers, minting client keys, mapping Byte aliases, tuning optimization actions, and reading per-request evidence.
- A measurement spine: every request carries a decision trace and a savings entry, and an offline benchmark compares a direct lane against the optimized lane on a fixed corpus.

## Repository layout

| Path | What it is |
|---|---|
| `apps/api` | Control plane and provider-compatible gateway. Python, FastAPI, async SQLAlchemy. See `apps/api/README.md`. |
| `apps/web` | Operator console. Next.js App Router, React, TypeScript. See `apps/web/README.md`. |
| `engines/byte-gateway` | Local streaming proxy sidecar. Go. See `engines/byte-gateway/README.md`. |
| `packages/cli` | `@bytevion/cli`, the terminal client. Node, oclif. See `packages/cli/README.md`. |
| `deploy/aws` | Container build and infrastructure for a managed deployment. |
| `scripts` | Build, deploy, and the continuous-integration gate suite. |

## Two interfaces

Byte exposes two surfaces on the same service.

**Control plane (`/api/v1`).** Account, provider setup, client keys, alias mapping, optimization settings, telemetry, and benchmarks. The console and the CLI talk to this surface. Requests authenticate with a session token or a CLI token. In development (`BYTE_REQUIRE_AUTH=0`) the control plane runs as a single default workspace without a login; production requires authentication.

**Gateway (`/v1`).** A compatible surface for application traffic: `/v1/chat/completions`, `/v1/messages`, `/v1/completions`, `/v1/models`, and attachments. Requests authenticate with a Byte API key (`Authorization: Bearer ...` or `x-api-key`). Application code sets the model id to a Byte alias, and Byte resolves the alias to the underlying provider reference server-side.

### Byte aliases

A Byte alias is a stable id you assign that maps to a provider model reference. Provider endpoint URLs, endpoint secrets, and the underlying model reference stay server-side; callers only ever see the alias. The `byte-router/auto` selector hands the per-request lane choice to Byte's router instead of pinning a single target.

## Canonical runtime actions

These are the optimization actions Byte applies on the request path. Each one is gated per workspace and per request, and each one is allowed to decide it has no opportunity on a given request.

| Action | What it does |
|---|---|
| Verified Work Reuse | Reuses a prior or cached answer when a calibrated reuse-validity check clears it, instead of a fixed similarity cutoff. |
| Context Distill | Compresses prompt and context, dropping filler while a faithfulness guard preserves meaning. |
| RAG Budget Controller | Reranks and orders retrieved evidence, then spends the retrieval budget on what survives. |
| Tool Contract Gate | Caches deterministic tool results and checks tool calls against their declared contract. |
| Output Bound + Structure | Derives an output contract and stop conditions, and closes the stream once the structure is complete. |
| Repair Not Retry | Repairs a structurally invalid answer deterministically instead of paying for a full re-generation. |
| Savings Ledger | Records the signed cost delta for each request and rolls it up, including negative and no-opportunity outcomes. |
| Gateway SLO Scheduler | Coalesces and schedules in-flight requests against a latency target. |
| Batch/Offline Mode | Submits eligible traffic as offline batch jobs for cost-optimized completion. |
| Runtime Evidence | Attaches a decision trace and method attribution to every request so the outcome is auditable. |
| Salvage Not Regenerate | Transmutes near-miss drafts (gray-zone cache entries, cascade probe answers, failing outputs, speculative pre-generations) into verified answers via one bounded verdict+edit call instead of regenerating. |
| Gateway-Virtual Toolspace | Pages absorbed tool results out of agent transcripts behind recall stubs and defers oversized tool/MCP catalogs behind a virtual search tool, both served gateway-side with zero harness changes. |
| Prefix Forge | Compiles prompts for provider caches: canonical tool serialization, a single cache-aware cost model that governs every prompt mutation, and prefix-affinity grouping. |
| Loop Sentinel | Reconstructs agentic trajectories from stateless calls, detects tool cycles/error streaks/budget burn, and intervenes with a non-destructive advisory ladder. |
| Loop Short-Circuit + Futures | Satisfies deterministic tool calls gateway-side so opted-in harness loops skip round trips, and pre-generates measurably dominant next turns under a daily budget (served only through salvage verification). |
| Byte Exchange | Composes the optimization stack per work class from measured expected-value bids, with memoized plans and regression-driven repricing. |

Several actions are backed by learned layers (routing, compression, reranking, reasoning budget, verifier confidence, and others). These ship in a shadow phase by default: the model runs and logs what it would have decided while a heuristic still drives the request. Promotion to the active phase is per workspace and is gated on measured quality. Cold start always falls back to the heuristic, so an untrained workspace behaves the same as a trained one until there is evidence to do better.

## Getting started

Prerequisites: Node 20 or newer, Python 3.12, and (only to build the gateway sidecar) Go 1.26.

Install dependencies:

```
npm --prefix apps/web install
python -m venv .venv
# Linux or macOS:  source .venv/bin/activate
# Windows:         .\.venv\Scripts\Activate.ps1
pip install -r apps/api/requirements.txt
```

Build the gateway sidecar. The `build:gateway` script targets Windows PowerShell; on Linux or macOS build the binary directly:

```
npm run build:gateway
# Linux or macOS:  (cd engines/byte-gateway && go build -o byte-gateway .)
```

Run the services in two terminals:

```
npm run dev:api    # control plane and /v1 gateway
npm run dev:web    # operator console
```

### Development services

| Service | Address |
|---|---|
| API (control plane and `/v1` gateway) | http://127.0.0.1:8010 |
| Operator console | http://127.0.0.1:3000 |
| Gateway sidecar | http://127.0.0.1:8090 |
| Sandbox service (optional, external) | http://127.0.0.1:2000 |

The API supervises the gateway sidecar by default and reports its state through `/api/v1/health`. The sandbox is an optional external code-execution service; the Tool Contract Gate degrades to off when it is not configured.

## Setup flow

1. Connect a provider in the console, or create a Byte alias that maps to a provider model reference.
2. Let Byte import the provider's models behind aliases, or map an alias yourself.
3. Open Optimizations and enable the actions that are ready for the workspace.
4. Run a Compare to capture a direct baseline before claiming savings.
5. Send runtime traffic through Chat, Code Assist, Batch, or `POST /api/v1/chat/complete`.
6. Read Requests and Operations for the signed cost delta, latency delta, quality state, queue wait, and repair status.
7. Trust the evidence state: an unconfigured or uncalibrated workspace reports `needs_setup`, `needs_calibration`, `no_opportunity`, or `unavailable` rather than a fabricated win.

## Configuration

Configuration is read from `BYTE_*` environment variables. `.env.example` lists the full set with defaults. The values you almost always set for a shared deployment:

```
BYTE_SECRET=replace-with-a-long-random-secret
BYTE_DATABASE_URL=postgresql+asyncpg://user:pass@host:5432/byte
BYTE_API_URL=http://127.0.0.1:8010
BYTE_WEB_ORIGIN=http://127.0.0.1:3000
NEXT_PUBLIC_BYTE_API_URL=http://127.0.0.1:8010
```

`BYTE_SECRET` is the root key. It signs session tokens and derives the per-workspace keys that encrypt provider secrets and tenant content. Inject it from a secret store and never commit it. The default database is local SQLite; point `BYTE_DATABASE_URL` at managed PostgreSQL for shared deployments.

Optimization actions and their learned layers have their own env controls (most accept `off`, `shadow`, or `active`). The defaults are safe to run as shipped. See `apps/api/README.md` for the grouped reference.

## Checks

The commands the continuous-integration suite runs, all available locally:

```
npm run check                  # migrations, API syntax, lint, web typecheck, quality gate, secret audit
npm run test:api               # API test suite with coverage
npm run coverage:gate          # coverage regression gate
npm run validate:native-outcomes
npm run brand:scan             # provider-neutrality and secret-surface scan
npm run build:web              # production web build
```

`CONTRIBUTING.md` explains each gate, the branch and commit conventions, and the migration discipline.

## Security and compliance

`SECURITY.md` maps the technical controls in this repository to the SOC 2, GDPR, and HIPAA Security Rule frameworks, and explains how to report a vulnerability privately. Report security issues to security@bytevion.com rather than opening a public issue.
