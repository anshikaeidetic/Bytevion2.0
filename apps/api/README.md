# Byte API

The API is the control plane and the provider-compatible gateway. It is a FastAPI service backed by async SQLAlchemy, and it owns provider configuration, alias routing, the optimization actions, telemetry, and the measurement spine.

The application object is built by `create_app()` in `byte_api/app.py` and exported as `main:app` for uvicorn.

## Stack

- FastAPI on Starlette, served by uvicorn.
- Async SQLAlchemy 2.0 with `asyncpg` for PostgreSQL and `aiosqlite` for local SQLite. Migrations via Alembic.
- `cryptography` (Fernet) for encryption at rest, `pyjwt` (HS256) for tokens. Password hashing and TOTP are implemented in `crypto.py` without extra dependencies.
- `httpx` for outbound provider and federated-sign-in calls. `tiktoken` for token counting.
- Document and media extraction libraries for attachments (PDF, Office formats, OCR, audio transcription).

Pinned versions live in `apps/api/requirements.txt`.

## Layout

Core modules under `byte_api/`:

| Module | Responsibility |
|---|---|
| `app.py` | Builds the app, the lifespan, the control-plane infra routes, and the `/v1` gateway routes. |
| `config.py` | `Settings`, read from `BYTE_*` env vars and cached by `get_settings()`. |
| `db.py` | Async engine, session dependency, and SQLite startup reconciliation. |
| `models.py` | All ORM models and the `EncryptedText` column type. |
| `schemas.py` | Pydantic request and response models. |
| `crypto.py` | Fernet keys, per-workspace key derivation, password hashing, JWT, TOTP. |
| `auth.py` | Sessions, refresh tokens, RBAC, federated sign-in, device-code, CLI tokens. |
| `security.py` | CORS and the security-headers middleware. |
| `services.py` | The orchestration core: request preparation, execution, telemetry, training. |
| `product.py` | Control-plane product routes (auth, setup, dashboards, optimizations, batch, chat, code). |
| `native_adapters.py` | Outbound provider client, adapter profiles, retries, and the per-host circuit breaker. |

The `byte_*` packages that sit next to `byte_api` (for example `byte_router`, `byte_compressor`, `byte_rag`, `byte_verifier`, `byte_semantic_cache`, `byte_kv_cache`) are the optimization engines. They are plain functions and dataclasses, imported into `services.py` and called in sequence on the request path. There is no plugin discovery; wiring is explicit.

## Request path

A gateway request flows through `services.py`:

1. `require_api_key` resolves the Byte API key and applies any optimization profile stored on the key.
2. `prepare_chat_payload` expands attachments, resolves the optimization flags for the workspace and request, and calls the action router (`byte_action_router.build_action_router_plan` / `apply_action_router_plan`) to decide which canonical actions fire and which have no opportunity.
3. `execute_chat` runs reuse lookup, the verification cascade, the provider call through the SLO scheduler (with provider fallback), self-consistency where enabled, deterministic repair and verification, output-contract expansion, and metrics recording.

The decision and the signed deltas are written to the `byte_requests` row, with method attribution and a decision trace.

### Adapter profiles

`native_adapters.py` abstracts providers behind adapter profiles: `byte_auto`, `byte_compatible`, `byte_reasoning`, `byte_messages`, `byte_generative`, and `byte_private`. `normalize_adapter_profile` canonicalizes input and maps legacy names. Provider hostnames, endpoint secrets, and model references stay server-side; the public surface only sees Byte aliases.

## Data model

Every tenant-scoped table is prefixed `byte_` and carries an indexed `org_id` foreign key to `byte_organizations`. Queries filter on `org_id`, and administrative routes require an elevated role.

Encryption at rest is applied two ways. The `EncryptedText` column type transparently encrypts content columns and tolerates legacy plaintext on read, so rollout needs no downtime. Provider secrets and other sensitive fields are stored in explicit `*_cipher` columns encrypted through `crypto.encrypt_text`. The global key derives from `BYTE_SECRET`; per-workspace keys derive as `HMAC-SHA256(BYTE_SECRET, "byte-org-<id>")`, so one workspace's derived key cannot read another's data.

`byte_requests` is the central telemetry table: raw cost, Byte cost, signed savings split by source, cost and latency reduction, quality-gate state, route and cache layers, and the decision trace.

## Authentication

Implemented in `auth.py` and `crypto.py`.

- Passwords: PBKDF2-HMAC-SHA256, 600k iterations, per-user salt, transparent rehash on login.
- Sessions: 15-minute HS256 access tokens plus rotating refresh tokens. Refresh tokens are hashed at rest, carry IP and user-agent, ride in an httponly cookie, and are individually revocable.
- Federated sign-in: OAuth 2.0 authorization-code flow, enabled when the client id and secret are configured, with signed short-lived state.
- Multi-factor: TOTP (RFC 6238), enroll then verify then enforce. The secret is stored server-side only.
- Terminal login: OAuth device-code flow issues a CLI token after the device is approved in the browser.
- Gateway keys: `byte_sk_live_*` keys stored as a SHA-256 hash, resolved by `require_api_key`.
- Roles: `owner > admin > member > billing > viewer`, enforced by capability-rank dependencies, with last-owner protection.

With `BYTE_REQUIRE_AUTH=0` (the development default) control-plane routes run as a synthetic owner in the default workspace. Production sets this to `1` and routes return 401 without a valid token. See `SECURITY.md` for the full control map.

## Optimization layers and training

Learned layers (router, compressor, reranker, reasoning budget, verifier confidence, reuse validity, triad value, adaptive temperature, self-consistency, token economics, output compiler) each have a versioned per-workspace model row with a `status` of `shadow` or `active`, and an env mode (`off`, `shadow`, `active`). Shadow logs the prediction without acting on it; active lets it influence the decision; an absent or cold-start model falls back to the heuristic. Retraining is an offline job (`retrain_job.py` calling `services.retrain_learned_models`), run on a schedule in managed deployments.

`dominance_benchmark.py` runs the offline comparison: each corpus prompt goes down a direct lane and an optimized lane through the real execution path, and the run reports cost, latency, accuracy, and quality deltas against fixed targets. Accuracy is scored by the production verifier, not a proxy.

## Configuration

`config.py` reads every setting from `BYTE_*` env vars at startup. Notable groups: core and identity (`BYTE_SECRET`, `BYTE_DATABASE_URL`, `BYTE_ENV`, `BYTE_REQUIRE_AUTH`), sessions and sign-in, networking and CORS, pricing and margin, the gateway and sidecar, provider fallback, the per-layer optimization modes, the Byte Frontier layer modes (`BYTE_SALVAGE_MODE`, `BYTE_TOOLSPACE_MODE`, `BYTE_PREFIX_FORGE_MODE`, `BYTE_LOOP_SENTINEL_MODE`, `BYTE_LOOP_SHORT_CIRCUIT_MODE`, `BYTE_CONVERSATION_FUTURES_MODE`, `BYTE_EXCHANGE_MODE` — all `off|shadow|active`, default shadow, each paired with a per-org opt-out toggle), and the feature kill switches. `.env.example` at the repository root lists the full set with defaults. `scripts/byte_frontier_benchmark.py` runs the three-lane dominance proof (direct vs orchestration vs frontier) through the real execute path.

## Migrations

Alembic versions run from `0001` to the current head in a single linear chain. `alembic/env.py` reads the database URL from `BYTE_DATABASE_URL`. On SQLite, `db.init_db()` also reconciles the schema at startup with idempotent additive statements, so local development needs no manual migration step. Managed PostgreSQL deployments run `alembic upgrade head` on start. The migration graph and schema drift are checked in CI (`npm run check:migrations`).

## Running and testing

```
npm run dev:api        # uvicorn on 127.0.0.1:8010
npm run test:api       # pytest with coverage
npm run lint:python    # ruff
```
