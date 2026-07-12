# Byte

Byte is a self-hosted AI spend control plane and exact-endpoint optimization gateway. Each Byte key is bound to a harness, model, person or service principal, team, and optional cost center. The gateway preserves the configured provider account, endpoint, model revision, native API surface, tools, generation parameters, modality, and requested capabilities.

Savings are reported only from provider usage, skipped provider work, paired certification, or external billing reconciliation. Requests without a safe opportunity pass through unchanged and remain in the all-traffic SLO denominator.

## Repository

| Path | Responsibility |
|---|---|
| `apps/api` | FastAPI control plane, native gateway, savings policy, proof worker, and enterprise analytics. |
| `apps/web` | Next.js admin portal. |
| `engines/byte-gateway` | Go streaming sidecar for native provider traffic. |
| `deploy/aws` | Container and infrastructure definitions. |
| `scripts` | Build, security, migration, brand, and exact-endpoint matrix checks. |

## Gateway

The key-authenticated gateway supports chat completions, text completions, Responses, Messages, embeddings, Gemini generateContent and Interactions, Cohere, Vertex, Bedrock, Azure, batch, streaming, tools, and multimodal requests. A request stays on its key-scoped endpoint and model. Cross-dialect translation is used only when that provider does not expose the harness dialect.

`model: auto` resolves to the model bound to the key. A model mismatch is rejected before the provider call. Legacy unscoped keys work only when the workspace has one enabled model.

Same-endpoint retries preserve provider errors. `BYTE_NATIVE_UNAVAILABLE` is reserved for an empty or unreachable upstream response.

## Savings Fabric

Byte composes methods over disjoint request regions:

| Method | Function |
|---|---|
| `byte_cache_lattice` | Selects exact prefix cache geometry, breakpoints, cache objects, and TTLs from expected net cost. |
| `byte_causal_context` | Stores typed content states and sends reconstructable context deltas while retaining constraints, failures, citations, and current resource state. |
| `byte_tool_graph` | Content-addresses stable tool schemas and applies certified native deferred loading or schema factoring. |
| `byte_asset_ledger` | Deduplicates embeddings and deterministic assets while restoring exact order and reusing same-endpoint handles. |
| `byte_exact_work` | Coalesces concurrent identical calls and reuses explicit idempotent retries without replaying ordinary stochastic responses. |
| `byte_verbatim_rail` | Off-by-default research path for certified vision models with an exact rail for identifiers, literals, numbers, hashes, negations, citations, and checksums. |

Every request starts as a `NativeRequestEnvelope` containing the untouched payload, normalized IR, endpoint contract hash, semantic proof hash, and capability signature. Planning is bounded by `min(25 ms, 10% of observed direct p50)`. Timeout or uncertainty returns the untouched request.

Algebraically exact methods activate immediately. Provider-contract methods require a successful capability probe. Model-interpreted methods require two independent windows of at least 30 eligible pairs. A certification activates only with positive cost-reduction LCB, zero direct-pass-to-Byte-fail cases, no endpoint mismatch, and non-positive TTFT, p50, and p95 latency UCBs.

The product SLO is calculated over rolling all-traffic spend:

```text
reduction = sum(direct_cost - byte_cost) / sum(direct_cost)
```

The target is a 95% lower confidence bound of at least 25%. No-op traffic remains in the denominator. Any verified quality regression, accounting inconsistency, latency failure, malformed native output, or endpoint mismatch demotes the affected certification immediately.

## Enterprise Intelligence

The admin portal provides AI Spend, People, Tools, Requests, Optimization Lab, Connections, Budgets, and Reconciliation. It combines Byte request attribution with read-only provider, cloud billing, seat, FOCUS, CSV, and invoice sources. Imported rows retain source granularity and attribution confidence; shared spend stays unallocated when the source cannot support user attribution.

Reconciliation uses invoice totals first, provider cost APIs second, and verified pricing calculations third. Source amount and currency are preserved. Connector secrets are encrypted, write-only, scope-checked, and redacted from logs.

SCIM Users and Groups, SSO identity links, principals, teams, cost centers, subscriptions, seats, budgets, and alerts use organization-scoped RBAC. Owners and admins see the workspace; managers see assigned teams; billing users receive redacted financial views; members see their usage; viewers receive aggregates only.

Raw prompt, response, tool-result, and stream recording is off by default. Byte stores hashes, usage, attribution, tool names, status, and timing unless an organization administrator explicitly enables raw retention. Disabling the setting purges retained run bundles and context payloads.

## Development

Prerequisites are Node.js 20 or newer, Python 3.12 or newer, and Go.

```powershell
npm --prefix apps/web install
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r apps/api/requirements.txt
npm run build:gateway
```

Run the API and portal in separate terminals:

```powershell
npm run dev:api
npm run dev:web
```

| Service | URL |
|---|---|
| API and gateway | `http://127.0.0.1:8010` |
| Admin portal | `http://127.0.0.1:3000` |
| Streaming sidecar | `http://127.0.0.1:8090` |

The Integrations page contains searchable setup and downloadable configuration for all 53 registered harnesses.

## Configuration

`.env.example` contains the environment contract. Shared deployments should set at least:

```dotenv
BYTE_ENV=production
BYTE_SECRET=replace-with-a-long-random-secret
BYTE_DATABASE_URL=postgresql+asyncpg://user:pass@host:5432/byte
BYTE_API_URL=https://admin.example.com
BYTE_WEB_ORIGIN=https://admin.example.com
NEXT_PUBLIC_BYTE_API_URL=https://admin.example.com
```

Provider certification credentials are read from worker environment variables and are never stored or printed. Customer-funded private endpoint jobs use encrypted organization credentials only after explicit opt-in. Shared deployments use PostgreSQL and run `alembic upgrade head`.

## Verification

```powershell
npm run check
npm run test:api
npm run coverage:gate
npm run build:web
npm run brand:scan
go test -race ./...
```

`npm run exact:matrix` validates the six-method registry, native surfaces, validators, all-traffic accounting, and all 53 harness configurations without live credentials. Live provider tests read credentials only from process environment.

Security reporting and control details are in `SECURITY.md`. Report vulnerabilities privately to security@bytevion.com.
