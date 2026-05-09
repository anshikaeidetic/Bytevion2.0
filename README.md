# >Byte_

`>Byte_` is a local native-provider control plane for reducing hosted API cost, latency, and quality loss with measured direct-vs-Byte evidence. The runtime exposes Byte aliases, encrypted provider setup, client keys, request telemetry, compare traces, batch jobs, gateway health, and canonical optimization controls.

Canonical runtime actions:

- Verified Work Reuse
- Context Distill
- RAG Budget Controller
- Tool Contract Gate
- Output Bound + Structure
- Repair Not Retry
- Savings Ledger
- Gateway SLO Scheduler
- Batch/Offline Mode
- Runtime Evidence

Provider endpoint URLs, endpoint secrets, and private adapter details stay server-side. Public product surfaces keep original native model names where users need them and Byte route IDs where Byte is responsible for routing.

## Commands

```powershell
npm --prefix apps/web install
python -m venv .venv
.\.venv\Scripts\python -m pip install -r apps/api/requirements.txt
npm run build:gateway
npm run dev:api
npm run dev:web
```

Checks:

```powershell
npm run check:api
npm run test:api
npm run check:web
npm run build:web
npm run validate:native-outcomes
npm run brand:scan
```

Development services:

```text
API: http://127.0.0.1:8010
UI:  http://127.0.0.1:3000
Byte Gateway sidecar: http://127.0.0.1:8090
Byte Sandbox: http://127.0.0.1:2000
```

Core setup flow:

```text
1. Create a Byte endpoint or model connection in the admin UI.
2. Let Byte import provider models behind Byte aliases, or create a Byte alias mapped to a private model reference.
3. Open Optimizations and enable canonical actions that are ready for the workspace.
4. Use Compare to capture a direct baseline before claiming savings.
5. Use Chat, Code Assist, Batch, or `/api/v1/chat/complete` for runtime traffic.
6. Inspect Requests and Operations for signed cost delta, latency delta, quality state, queue wait, repair status, and no-opportunity outcomes.
7. Byte reports `needs_setup`, `needs_calibration`, `no_opportunity`, or `unavailable` instead of synthetic wins when evidence is missing.
```

Required environment values for shared deployments:

```powershell
$env:BYTE_SECRET="replace-with-a-long-random-secret"
$env:BYTE_DATABASE_URL="postgresql+asyncpg://user:pass@host:5432/byte"
```

Native provider profile values:

```powershell
$env:BYTE_MODEL_GATEWAY_AUTO_URL=""
$env:BYTE_MODEL_GATEWAY_COMPATIBLE_URL=""
$env:BYTE_MODEL_GATEWAY_REASONING_URL=""
$env:BYTE_MODEL_GATEWAY_MESSAGES_URL=""
$env:BYTE_MODEL_GATEWAY_GENERATIVE_URL=""
$env:BYTE_MODEL_GATEWAY_PRIVATE_URL=""
$env:BYTE_NATIVE_OUTCOME_ENABLED="1"
$env:BYTE_NATIVE_OUTCOME_VALIDATE_ON_START="0"
$env:BYTE_SANDBOX_URL=""
$env:NEXT_PUBLIC_BYTE_API_URL="http://127.0.0.1:8010"
```

Brand scan:

```powershell
$env:BYTE_BRAND_DENYLIST="comma,separated,private,terms"
npm run brand:scan
```

Third-party legal notices are isolated under `legal/` and are not part of the runtime product UI or product documentation.
