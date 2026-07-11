# Byte API

The Byte API is the control plane, compatible gateway, exact-endpoint runtime, and measurement service. It uses FastAPI, async SQLAlchemy, Alembic, and `httpx`.

`byte_api.app:create_app` builds the application. `main:app` is the uvicorn entry point.

## Core modules

| Module | Responsibility |
|---|---|
| `app.py` | Application lifecycle, control-plane routes, and `/v1` gateway surfaces. |
| `auth.py` | Sessions, refresh tokens, role checks, and federated sign-in. |
| `config.py` | Active `BYTE_*` environment settings. |
| `db.py` | Async engine, sessions, and local SQLite startup reconciliation. |
| `models.py` | Current ORM schema and encrypted column types. |
| `services.py` | Endpoint resolution, payload preparation, execution, and request accounting. |
| `native_adapters.py` | Native request/response translation and same-endpoint transport. |
| `exact_optimization.py` | Six-method registry, eligibility, endpoint identity, compaction, usage trust, validators, and gate math. |
| `exact_benchmark.py` | Randomized paired direct/Byte execution and normalized sample persistence. |
| `exact_routes.py` | Integrations, registry, gate cells, paired samples, request effects, and matrix execution. |
| `harness_catalog.py` | The 53 supported harness definitions and configuration renderer. |

## Exact request path

1. The Byte key resolves its required harness and model scope.
2. `prepare_chat_payload` captures the untouched direct payload and endpoint identity.
3. The runtime classifies the gate cell and loads only active methods for that exact cell.
4. Eligible methods run inside `min(25 ms, 10% of observed direct p50)`; timeout or uncertainty returns the untouched payload.
5. The native adapter calls the same configured endpoint and model, preserving generation parameters, tools, stream mode, and modality.
6. Provider usage is checked against structural and tokenizer bounds. Suspicious usage becomes `usage_untrusted` and cannot create a savings claim.
7. Request effects and trusted physical/cache movement are persisted after the caller-visible response path.

Same-endpoint retry is the only retry policy. Native errors retain their status and body in the gateway-specific error envelope. There is no endpoint or model substitution.

## Proof

`run_exact_pair` randomizes direct/Byte order and measures planning, lookup, TTFT, full latency, retries, caller-visible persistence, usage, cost, endpoint identity, and task quality. Direct execution calls the native adapter without Byte request persistence.

Gate cells are keyed by adapter, endpoint capability fingerprint, model, API surface, workload family, stream mode, tool mode, modality, harness, method, and method version. Two independent windows of at least 30 eligible pairs are required for activation. The gate evaluates at most the latest 100 samples from 30 days.

Deterministic validators cover code compilation/tests, unified diffs, JSON schema, numeric answers, RAG citations, tool traces, embeddings, audio WER, and media answers. Blinded judging is reserved for tasks without a deterministic oracle.

## Data and identity

Tenant rows carry `org_id`. Provider secrets use encrypted `*_cipher` columns. Content columns use `EncryptedText`. `BYTE_SECRET` signs sessions and derives workspace encryption keys.

Each gateway key stores only a hash and is bound to one harness and model. `/v1/models` exposes only that model. `model: auto` resolves to it; a scope mismatch fails before provider transport.

Migration `0112` removes retired policy, training, terminal-authentication, and multi-model data, then creates:

- `byte_optimization_gate_cells`
- `byte_optimization_paired_samples`
- `byte_request_method_effects`

The migration is intentionally irreversible.

## Run and test

```powershell
npm run dev:api
npm run check:migrations
npm run lint:python
npm run test:api
npm run exact:matrix
```

Live credentials must come from process environment or the deployment secret store. Tests and scripts must never print or persist them.
