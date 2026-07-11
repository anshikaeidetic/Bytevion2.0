# Byte

Byte is a self-hosted control plane and exact-endpoint optimization gateway for native model APIs. A Byte key is bound to one harness and one model. Every request keeps the configured provider, endpoint, credential, model, generation parameters, tools, modality, and requested capabilities.

Byte activates an optimization only after paired direct and Byte measurements prove that the exact provider/model/workload/harness cell clears the cost, latency, and quality contract. Requests with no safe opportunity pass through unchanged and are reported as `no_safe_opportunity`.

## Repository

| Path | Responsibility |
|---|---|
| `apps/api` | FastAPI control plane, compatible gateway, exact policy, proof system, and telemetry. |
| `apps/web` | Next.js admin portal. |
| `engines/byte-gateway` | Go streaming sidecar for the same configured endpoint. |
| `deploy/aws` | Container and infrastructure definitions. |
| `scripts` | Local build, audit, migration, and exact-matrix checks. |

## API surfaces

The control plane is under `/api/v1`. It manages identity, provider connections, models, scoped keys, billing, receipts, run bundles, MCP, batch work, diagnostics, request inspection, integrations, and optimization proof.

The key-authenticated gateway exposes:

- `/v1/chat/completions`
- `/v1/completions`
- `/v1/responses`
- `/v1/messages`
- `/v1/embeddings`
- `/v1/models`

`model: auto` resolves to the model bound to the Byte key. A different model is rejected before any provider call. Legacy unscoped keys resolve only when their workspace has exactly one enabled model.

Provider failures are returned in the matching gateway error envelope after same-endpoint retries. Byte never switches the endpoint or model.

## Automatic policy

The runtime contains six optimization methods:

| Method | Eligible work |
|---|---|
| Deterministic exact reuse | Identical, tool-free requests with the same endpoint identity. |
| Duplicate-request coalescing | Concurrent requests with identical endpoint and request identity. |
| Provider-prefix caching | Content-preserving cache controls on endpoints that support them. |
| Reversible context compaction | Exact duplicate context, RAG, and tool-output segments with recall handles. |
| Exact payload deduplication | Duplicate schemas, embedding inputs, and media while restoring result order. |
| Deterministic agent-loop recall | Repeated tool results with exact tool name, arguments, result, and turn pairing. |

Verifiers, capability observations, receipts, and the savings ledger are proof infrastructure. They do not create savings or optimization method IDs.

Each gate cell includes the adapter, endpoint capability fingerprint, model, API surface, workload family, stream mode, tool mode, modality, harness, and method version. Promotion requires two consecutive passing windows with at least 30 paired eligible samples each. The latest 100 samples within 30 days are evaluated.

A passing window requires:

- at least 25% weighted cost reduction at the 95% lower confidence bound;
- no direct-pass-to-Byte-fail case;
- TTFT, p50 latency, and p95 latency deltas no greater than zero at their 95% upper confidence bounds;
- trusted usage, matching endpoint identity, and a passing task validator.

Any verified quality regression, latency failure, accounting inconsistency, or endpoint mismatch demotes the cell immediately. Only provider-reported, cache-skipped, or paired-measured savings enter headline telemetry.

## Development

Prerequisites: Node.js 20 or newer, Python 3.12 or newer, and Go for the sidecar.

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

In the admin portal, connect a provider, enable one or more models, then create a key bound to one harness and one model. The Integrations page contains searchable setup and downloadable configuration for all supported harnesses.

## Configuration

`.env.example` contains the active environment contract. Shared deployments should set at least:

```dotenv
BYTE_ENV=production
BYTE_SECRET=replace-with-a-long-random-secret
BYTE_DATABASE_URL=postgresql+asyncpg://user:pass@host:5432/byte
BYTE_API_URL=https://admin.example.com
BYTE_WEB_ORIGIN=https://admin.example.com
NEXT_PUBLIC_BYTE_API_URL=https://admin.example.com
```

Inject `BYTE_SECRET` and provider credentials from a secret store. Do not commit them. Local development defaults to SQLite; shared deployments use PostgreSQL and run `alembic upgrade head`.

## Verification

```powershell
npm run check
npm run test:api
npm run coverage:gate
npm run build:web
npm run brand:scan
go test ./...
```

`npm run exact:matrix` checks the six-method registry, gate statistics, task validators, API surfaces, and all 53 integration configurations without live credentials. A live matrix is run through the authenticated admin endpoint and reads its token and model only from process environment.

Security reporting and control details are in `SECURITY.md`. Report vulnerabilities privately to security@bytevion.com.
