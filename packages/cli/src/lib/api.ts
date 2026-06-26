import { randomUUID } from 'node:crypto'
import { openAsBlob } from 'node:fs'
import { basename } from 'node:path'

import { getByteKeyPrefix } from './credentials'
import { ByteError, byteErrorFromResponse } from './errors'

// CLI version stamped onto every request via X-Byte-Client. Read lazily from the
// package manifest so the header always matches the installed build, with a safe
// fallback when the manifest is not resolvable (e.g. a bundled binary).
function clientVersion(): string {
  try {
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    return String(require('../../package.json').version || '0')
  } catch {
    return '0'
  }
}
const CLIENT_TAG = `byte-cli/${clientVersion()}`

const DEFAULT_TIMEOUT_MS = 30_000
const DEFAULT_MAX_RETRIES = 3
const RETRY_BASE_MS = 300
const RETRY_CAP_MS = 4_000
// How long a stream may sit with no data before we consider it stalled and abort the read
// (BV-040). Reset on every chunk, so a healthy stream that keeps emitting (even slowly) never
// trips it; only a gateway that opened the body and then went silent does. Generous because
// long model "thinking" gaps between tokens are normal.
const STREAM_INACTIVITY_MS = 120_000

// Status codes that are safe to retry: request timeouts, too-early, rate limits, and
// the transient 5xx family. 4xx other than these are deterministic and never retried.
const RETRYABLE_STATUS = new Set([408, 425, 429, 500, 502, 503, 504])

// Per-call knobs. All optional so existing call sites keep today's behavior:
//   timeoutMs    abort the request after this many ms (default 30000)
//   maxRetries   total attempts cap for retryable calls (default 3)
//   idempotencyKey  makes a non-idempotent method (POST/PATCH) retry-safe and is
//                   forwarded as the Idempotency-Key header so the server dedupes
//   inactivityTimeoutMs  streaming only: abort the read if no chunk arrives within this
//                   window (reset per chunk). Bounds a stalled stream so it cannot hang
//                   the CLI forever. Defaults to STREAM_INACTIVITY_MS.
export interface ByteApiOptions {
  timeoutMs?: number
  maxRetries?: number
  idempotencyKey?: boolean
  inactivityTimeoutMs?: number
}

interface RequestOptions extends ByteApiOptions {
  body?: unknown
  // A pre-encoded multipart body (attachment uploads) handed to fetch VERBATIM: never
  // JSON-encoded, and never given a Content-Type here — fetch derives the multipart
  // boundary header from the FormData itself. Mutually exclusive with `body`. (Typed as
  // FormData, the one non-JSON body shape this client sends; @types/node exposes no global
  // BodyInit to widen to.)
  rawBody?: FormData
  auth?: string
  // Explicit Idempotency-Key value. When set the request is retry-safe regardless of
  // method, and the value is sent so the server can dedupe replays of the same write.
  idempotencyKeyValue?: string
  // Override the Accept header. Defaults to application/json; SSE connects pass
  // text/event-stream so the same transport path can open a stream.
  accept?: string
  // An external abort signal combined with the per-request timeout. The streaming path uses
  // this to wire an inactivity watchdog (BV-040): aborting it tears down the in-flight body
  // so a stalled stream cannot hang the reader forever.
  signal?: AbortSignal
  // BV-001: capture the EXACT server response bytes (before JSON.parse collapses 0.0 to 0) so an
  // exported receipt/proof artifact can be written verbatim and verify offline byte-for-byte.
  onRaw?: (text: string) => void
}

// A method is inherently safe to replay when it has no side effects on the server.
function idempotent(method: string): boolean {
  const m = method.toUpperCase()
  return m === 'GET' || m === 'HEAD' || m === 'OPTIONS' || m === 'PUT' || m === 'DELETE'
}

// Full-jitter backoff (AWS-style): a uniform sample in [0, min(cap, base * 2^attempt)].
// Spreading retries avoids a thundering herd when many clients fail at once.
function jitterDelay(attempt: number): number {
  const ceiling = Math.min(RETRY_CAP_MS, RETRY_BASE_MS * 2 ** attempt)
  return Math.floor(Math.random() * ceiling)
}

// An explicit Retry-After is the server telling us exactly how long to wait; we honor it as
// given and do NOT clamp it to the jitter cap. Clamping a "wait 30s" down to 4s makes the
// client hammer a rate-limited endpoint three more times and give up early, the opposite of
// what the header asked for. We bound it only by the most generous ceiling we will ever wait
// on a single retry (a defensive guard against an absurd header), well above the jitter cap.
const RETRY_AFTER_MAX_MS = 120_000

// Honor a server Retry-After header (seconds, or an HTTP-date) when present; otherwise
// fall back to jittered backoff. Negative/garbage values fall through to the backoff.
function retryAfterMs(res: Response | undefined, attempt: number): number {
  const header = res?.headers.get('retry-after')
  if (header) {
    const secs = Number(header)
    if (Number.isFinite(secs) && secs >= 0) return Math.min(secs * 1000, RETRY_AFTER_MAX_MS)
    const when = Date.parse(header)
    if (!Number.isNaN(when)) {
      const delta = when - Date.now()
      if (delta > 0) return Math.min(delta, RETRY_AFTER_MAX_MS)
    }
  }
  return jitterDelay(attempt)
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

// Outcome of a single transport attempt: either a Response (any status) or the raw
// network/abort error. The retry loop inspects both to decide whether to try again.
interface SendResult {
  res?: Response
  error?: unknown
}

export class ByteApi {
  private readonly baseUrl: string
  private readonly token?: string
  private readonly defaults: Required<Pick<ByteApiOptions, 'timeoutMs' | 'maxRetries'>>
  // Date header from the most recent successful response, for clock-skew checks.
  private lastServerDate?: number

  constructor(baseUrl: string, token?: string, opts: ByteApiOptions = {}) {
    this.baseUrl = baseUrl.replace(/\/+$/, '')
    this.token = token
    this.defaults = {
      timeoutMs: opts.timeoutMs ?? DEFAULT_TIMEOUT_MS,
      maxRetries: opts.maxRetries ?? DEFAULT_MAX_RETRIES,
    }
  }

  // Single transport attempt. Builds the standard header set, applies an abort timeout,
  // and returns the Response or the thrown transport error without interpreting status.
  private async _send(method: string, path: string, opts: RequestOptions): Promise<SendResult> {
    const headers: Record<string, string> = {
      Accept: opts.accept ?? 'application/json',
      'X-Request-ID': randomUUID(),
      'X-Byte-Client': CLIENT_TAG,
    }
    const auth = opts.auth ?? this.token
    if (auth) headers.Authorization = `Bearer ${auth}`
    if (opts.body !== undefined) headers['Content-Type'] = 'application/json'
    if (opts.idempotencyKeyValue) headers['Idempotency-Key'] = opts.idempotencyKeyValue

    const timeoutMs = opts.timeoutMs ?? this.defaults.timeoutMs
    try {
      // The per-request connect/read timeout. Combine it with any caller-supplied signal (the
      // streaming inactivity watchdog) so EITHER firing aborts the fetch. AbortSignal.any lets a
      // stalled stream's watchdog tear down the body while still honoring the hard timeout. Built
      // INSIDE the try: AbortSignal.timeout() throws a RangeError on a negative/over-range value,
      // and that must be caught here so transportError can classify it as a usage error (BV-052),
      // not escape uncaught as a raw RangeError.
      const timeoutSignal = AbortSignal.timeout(timeoutMs)
      const signal = opts.signal ? AbortSignal.any([timeoutSignal, opts.signal]) : timeoutSignal
      const res = await fetch(`${this.baseUrl}${path}`, {
        method,
        headers,
        body:
          opts.rawBody !== undefined
            ? opts.rawBody
            : opts.body === undefined
              ? undefined
              : JSON.stringify(opts.body),
        signal,
      })
      return { res }
    } catch (error) {
      return { error }
    }
  }

  // Map a transport-layer throw to a ByteError. There are three distinct classes here and
  // they MUST NOT be collapsed into one (BV-052):
  //   - AbortError/TimeoutError: the request was in flight and the deadline fired -> a
  //     retryable timeout (exit 5), it sits alongside offline as a round-trip failure.
  //   - RangeError / a URL-parse TypeError: a LOCAL input fault, not the network. A negative
  //     `--timeout-ms` reaches AbortSignal.timeout() and throws RangeError; a malformed
  //     `--base-url` makes fetch() throw a "Failed to parse URL" TypeError (cause: Invalid
  //     URL). Blaming these on the network ("you may be offline", exit 5) sends the user to
  //     `doctor` for a typo only they can fix -> classify as a usage error (exit 2).
  //   - Everything else (incl. a "fetch failed" TypeError with a system cause): offline (5).
  private transportError(error: unknown, requestId?: string): ByteError {
    const name = (error as { name?: string } | undefined)?.name
    if (name === 'AbortError' || name === 'TimeoutError') {
      return new ByteError(
        `Request to ${this.baseUrl} timed out`,
        'BYTE_API_TIMEOUT',
        5,
        0,
        requestId,
      )
    }
    if (this.isLocalInputError(error)) {
      const message = error instanceof Error ? error.message : 'invalid request configuration'
      return new ByteError(
        `Invalid request configuration: ${message}`,
        'BYTE_USAGE',
        2,
        undefined,
        requestId,
      )
    }
    const message = error instanceof Error ? error.message : 'network error'
    return new ByteError(`Cannot reach ${this.baseUrl} (${message})`, 'BYTE_API_OFFLINE', 5, 0, requestId)
  }

  // True when a thrown transport error is really a local misconfiguration (a bad timeout or a
  // malformed base URL) rather than a network condition. A RangeError is always local input
  // (e.g. a negative/over-range timeout reaching AbortSignal.timeout). A TypeError is local
  // ONLY when it is the URL-parse failure ("Failed to parse URL" / an Invalid-URL cause); the
  // "fetch failed" network wrapper is also a TypeError but carries a system-error cause and
  // must stay classified as offline.
  private isLocalInputError(error: unknown): boolean {
    if (error instanceof RangeError) return true
    if (error instanceof TypeError) {
      const msg = (error.message || '').toLowerCase()
      if (msg.includes('parse url') || msg.includes('invalid url')) return true
      const cause = (error as { cause?: unknown }).cause
      const causeMsg = cause instanceof Error ? (cause.message || '').toLowerCase() : String(cause ?? '').toLowerCase()
      if (causeMsg.includes('invalid url')) return true
    }
    return false
  }

  async request<T = any>(method: string, path: string, opts: RequestOptions = {}): Promise<T> {
    const canRetry = idempotent(method) || Boolean(opts.idempotencyKey) || Boolean(opts.idempotencyKeyValue)
    // A retry-safe write needs a stable Idempotency-Key so the server can dedupe replays.
    // Caller-supplied value wins; otherwise mint one when the call opts into idempotency.
    const idemValue =
      opts.idempotencyKeyValue ?? (opts.idempotencyKey && !idempotent(method) ? randomUUID() : undefined)
    const maxAttempts = Math.max(1, opts.maxRetries ?? this.defaults.maxRetries)
    const sendOpts: RequestOptions = { ...opts, idempotencyKeyValue: idemValue }

    let lastError: ByteError | undefined
    for (let attempt = 0; attempt < maxAttempts; attempt++) {
      const { res, error } = await this._send(method, path, sendOpts)

      if (error) {
        // No response means no server request id to carry.
        lastError = this.transportError(error)
        // A local input fault (bad timeout / malformed base URL -> exit 2) is deterministic:
        // it will throw identically on every attempt, so never burn retries on it. Only
        // genuine network/timeout failures are retryable, and only for safe calls.
        if (lastError.exit !== 2 && canRetry && attempt < maxAttempts - 1) {
          await delay(jitterDelay(attempt))
          continue
        }
        throw lastError
      }

      const response = res as Response
      const requestId = response.headers.get('x-request-id') || undefined
      const dateHeader = response.headers.get('date')
      if (dateHeader) {
        const parsed = Date.parse(dateHeader)
        if (!Number.isNaN(parsed)) this.lastServerDate = parsed
      }

      const text = await response.text()
      if (response.ok) opts.onRaw?.(text)
      let data: any
      if (text) {
        try {
          data = JSON.parse(text)
        } catch {
          data = text
        }
      }

      if (!response.ok) {
        const err = byteErrorFromResponse(data, response.status, response.statusText)
        if (requestId) (err as { requestId?: string }).requestId = requestId
        // Retry transient statuses for safe calls; honor Retry-After when offered.
        if (canRetry && RETRYABLE_STATUS.has(response.status) && attempt < maxAttempts - 1) {
          lastError = err
          await delay(retryAfterMs(response, attempt))
          continue
        }
        throw err
      }
      return data as T
    }
    // Loop only falls through after exhausting attempts on a retryable failure: surface the
    // real last error (network/timeout or HTTP), never a synthetic one.
    throw lastError ?? new ByteError(`Request to ${this.baseUrl} failed`, 'BYTE_HTTP_ERROR', 1, 0)
  }

  // Last observed server Date header, in epoch ms, or undefined if no successful response
  // has been seen yet. Used by `bytevion doctor` style clock-skew checks.
  serverTime(): number | undefined {
    return this.lastServerDate
  }

  // --- device auth ---
  deviceStart(clientName: string) {
    return this.request('POST', '/api/v1/auth/device/start', { body: { client_name: clientName } })
  }

  // Device-code poll. When the caller passes the per-flow idempotencyKey, that value is sent
  // as the Idempotency-Key header AND makes this POST retry-safe, so a transient drop of the
  // approved response is retried in place and the server replays the same token instead of
  // letting it slip into an expired/consumed state.
  deviceToken(deviceCode: string, idempotencyKey?: string) {
    return this.request('POST', '/api/v1/auth/device/token', {
      body: { device_code: deviceCode },
      idempotencyKeyValue: idempotencyKey,
    })
  }

  me() {
    return this.request('GET', '/api/v1/auth/me')
  }

  // Exchange the current CLI token for a fresh one before it expires. GET-like in effect
  // but a POST by contract; idempotent on the server, so it is safe to retry.
  cliRefresh() {
    return this.request('POST', '/api/v1/auth/cli/refresh', { body: {}, idempotencyKey: true })
  }

  cliLogout() {
    return this.request('POST', '/api/v1/auth/cli/logout', { body: {} })
  }

  sessions() {
    return this.request('GET', '/api/v1/cli/sessions')
  }

  revokeSession(id: string) {
    return this.request('DELETE', `/api/v1/cli/sessions/${encodeURIComponent(id)}`)
  }

  // --- Byte keys ---
  keysList() {
    return this.request('GET', '/api/v1/keys')
  }

  keysCreate(body: Record<string, unknown>, idempotencyKey?: string) {
    return this.request('POST', '/api/v1/keys', { body, idempotencyKeyValue: idempotencyKey })
  }

  // Mint a Byte client key whose stored optimization profile carries a per-scope identity
  // (e.g. {tool, workspace}). The key-create route persists the overrides object as the
  // key's optimization_overrides_json, which the gateway's _apply_key_profile injects on
  // /v1/chat/completions + /v1/completions for env-only harnesses. `scope` is merged into
  // the overrides so the same call can also bind a preset / layer toggles. Thin wrapper
  // over keysCreate so the resilient transport + idempotency path is shared.
  createClientKey(
    args: { name: string; preset?: string; scope?: Record<string, unknown>; overrides?: Record<string, unknown> },
    idempotencyKey?: string,
  ) {
    const overrides: Record<string, unknown> = { ...(args.overrides ?? {}) }
    if (args.scope && Object.keys(args.scope).length) overrides.scope = args.scope
    const body: Record<string, unknown> = { name: args.name }
    if (args.preset) body.preset = args.preset
    if (Object.keys(overrides).length) body.optimization_overrides = overrides
    return this.keysCreate(body, idempotencyKey)
  }

  // DELETE is idempotent and the resilient client retries it; encode the id so a value with
  // a slash/?/.. can never reshape the path onto a different resource (BV-041), matching every
  // other id-bearing route (revokeSession/requestDetail/runDetail/batchGet).
  keysRevoke(id: number | string) {
    return this.request('DELETE', `/api/v1/keys/${encodeURIComponent(String(id))}`)
  }

  // Rotate a key. An optional body carries fields the rotate route accepts (e.g. `preset`
  // to rebind the new key's default optimization preset); omitted callers send `{}` exactly
  // as before, so the no-arg path is byte-identical to the prior behavior.
  //
  // A stable Idempotency-Key makes rotate retry-safe (BV-006): rotation invalidates the old
  // secret server-side, so if the new-secret response is dropped on a flaky network a naive
  // retry would either lock the user out (old secret dead, new secret never seen) or mint a
  // SECOND rotation. With the key the server dedupes the replay and returns the SAME new
  // secret. The key is minted per call (one stable value reused across this call's retries),
  // and the id is encodeURIComponent'd to close the same path-injection gap as revoke (BV-041).
  keysRotate(id: number | string, body: Record<string, unknown> = {}) {
    return this.request('POST', `/api/v1/keys/${encodeURIComponent(String(id))}/rotate`, {
      body,
      idempotencyKey: true,
    })
  }

  // --- providers (BYOK) ---
  providersList() {
    return this.request('GET', '/api/v1/model-connections')
  }

  providersAdd(body: Record<string, unknown>, idempotencyKey?: string) {
    return this.request('POST', '/api/v1/model-connections', { body, idempotencyKeyValue: idempotencyKey })
  }

  providersRotate(id: number, apiKey: string) {
    return this.request('PATCH', `/api/v1/model-connections/${id}`, { body: { api_key: apiKey } })
  }

  // Remove an upstream provider connection (and the models it imported). Mirrors mcpRemove;
  // DELETE is idempotent so the resilient client retries it safely.
  providersRemove(id: number) {
    return this.request('DELETE', `/api/v1/model-connections/${id}`)
  }

  providersTest(id: number) {
    return this.request('POST', `/api/v1/model-connections/${id}/fetch-models`, { body: {} })
  }

  // Enable an imported provider model so the gateway can route to it. Imported models
  // arrive disabled; without enabling at least one, the gateway returns
  // BYTE_ALIAS_NOT_CONFIGURED. Setup/providers-add call this on the model the user picks.
  modelEnable(id: number) {
    return this.request('PATCH', `/api/v1/models/${id}`, { body: { enabled: true } })
  }

  // Toggle an imported model's enabled flag. Powers `providers enable/disable <alias>` so a
  // user can (de)activate a specific model without re-adding the provider.
  modelSetEnabled(id: number, on: boolean) {
    return this.request('PATCH', `/api/v1/models/${id}`, { body: { enabled: on } })
  }

  modelsList() {
    return this.request('GET', '/api/v1/models')
  }

  // Toggle direct-vs-Byte comparison eligibility. Two priced models with compare on
  // form the auto-pair `bytevion compare` needs; one is enough for `bytevion compare --model <alias>`.
  modelCompare(id: number, on: boolean) {
    return this.request('PATCH', `/api/v1/models/${id}`, { body: { compare_enabled: on } })
  }

  // Set verified manual pricing (USD per million tokens) on a model so cost/savings compare
  // works for custom-provider models the catalog can't price automatically.
  modelSetPricing(id: number, inputPerMillion: number, outputPerMillion: number) {
    return this.request('PATCH', `/api/v1/models/${id}`, {
      body: { input_price_per_million: inputPerMillion, output_price_per_million: outputPerMillion },
    })
  }

  // --- MCP servers (Byte-hosted) ---
  mcpServers() {
    return this.request('GET', '/api/v1/mcp/servers')
  }

  mcpAdd(body: Record<string, unknown>, idempotencyKey?: string) {
    return this.request('POST', '/api/v1/mcp/servers', { body, idempotencyKeyValue: idempotencyKey })
  }

  mcpRemove(id: number) {
    return this.request('DELETE', `/api/v1/mcp/servers/${id}`)
  }

  mcpTest(id: number) {
    return this.request('POST', `/api/v1/mcp/servers/${id}/test`, { body: {} })
  }

  // --- optimizations ---
  optShow() {
    return this.request('GET', '/api/v1/optimizations')
  }

  optPatch(body: Record<string, unknown>) {
    return this.request('PATCH', '/api/v1/optimizations', { body })
  }

  // --- observability ---
  // Usage timeseries. `granularity` keeps the original positional contract (day/hour); the
  // optional window/cap come from `usage --since/--until/--limit` and are only appended when
  // present, so the no-arg call is byte-identical to the prior single-param behavior.
  usage(granularity: string, opts: { since?: string; until?: string; limit?: number } = {}) {
    const qs = new URLSearchParams({ granularity })
    if (opts.since) qs.set('since', opts.since)
    if (opts.until) qs.set('until', opts.until)
    if (typeof opts.limit === 'number' && Number.isFinite(opts.limit)) qs.set('limit', String(opts.limit))
    return this.request('GET', `/api/v1/usage/timeseries?${qs.toString()}`)
  }

  dashboard() {
    return this.request('GET', '/api/v1/dashboard/summary')
  }

  // Recent request ledger. Passthrough with an optional `limit` so `bytevion requests --limit`
  // can cap the page without changing the no-arg behavior (the server applies its default).
  requests(opts: { limit?: number } = {}) {
    const qs = new URLSearchParams()
    if (typeof opts.limit === 'number' && Number.isFinite(opts.limit)) qs.set('limit', String(opts.limit))
    const suffix = qs.toString()
    return this.request('GET', `/api/v1/requests${suffix ? `?${suffix}` : ''}`)
  }

  requestDetail(id: string | number) {
    return this.request('GET', `/api/v1/requests/${encodeURIComponent(String(id))}`)
  }

  // Verifier/repair receipts + the persisted decision trace for one request - the data
  // `bytevion inspect` renders under the cost/token movement sections.
  decisionTrace(id: string | number) {
    return this.request('GET', `/api/v1/requests/${encodeURIComponent(String(id))}/decision-trace`)
  }

  // --- receipts (F-receipts): the signed, append-only economic hash chain ---
  // Export the org's receipt document: the entry chain + a single signed checkpoint
  // envelope, scoped to an optional [since, until) window. The server emits the canonical
  // shape `receipt verify` recomputes offline. `byteKeyOrToken` authenticates: a byte key
  // (byte_sk_live_) OR the control token both resolve the same org server-side, so either
  // works as the `auth` override. GET is idempotent, so the resilient client retries it
  // safely; `since`/`until` are only appended when present so the no-window call is clean.
  receiptExport(byteKeyOrToken: string, opts: { since?: string; until?: string } = {}, onRaw?: (text: string) => void) {
    const qs = new URLSearchParams()
    if (opts.since) qs.set('since', opts.since)
    if (opts.until) qs.set('until', opts.until)
    const suffix = qs.toString()
    return this.request('GET', `/api/v1/receipts/export${suffix ? `?${suffix}` : ''}`, { auth: byteKeyOrToken, onRaw })
  }

  // --- Byte Agent Workload Planner (BAWP): the cost-based query optimizer for an agent's
  // whole LLM workload. Every endpoint is plan-only and mutates no live traffic; the worst
  // case is today (the planner refuses any plan that is not never-worse vs its own baseline).
  //
  // planDryRun: compile a task into a NO-EXECUTION costed step DAG (the EXPLAIN PLAN). The
  // server emits the canonical PLAN IR the CLI renders. `model`/`preset` bias the plan;
  // `from_session` costs a recorded session's counterfactual plan instead of a fresh task.
  // POST, but a pure projection on the server (no ByteRouterDecision rows are written), so it
  // opts into idempotent retry - a transient drop re-requests the same deterministic plan.
  planDryRun(
    task: string,
    opts: { model?: string; preset?: string; fromSession?: string } = {},
  ) {
    const body: Record<string, unknown> = { task }
    if (opts.model) body.model = opts.model
    if (opts.preset) body.preset = opts.preset
    if (opts.fromSession) body.from_session = opts.fromSession
    return this.request('POST', '/api/v1/plan', { body, idempotencyKey: true })
  }

  // planExecute: run a previously-compiled signed plan and reconcile projected-vs-actual. The
  // server returns the same IR with each node carrying actual_cost_delta_usd /
  // actual_latency_delta_ms and reconciled_by:"request_id" (attribution joins the ledger on the
  // request_ids captured from the execute path, never a time-window). This one DOES spend
  // provider tokens, so it is a plain non-idempotent POST: never auto-replayed.
  planExecute(planId: string) {
    return this.request('POST', `/api/v1/plan/${encodeURIComponent(planId)}/execute`, { body: {} })
  }

  // planVerify: prove the optimized run was never-worse vs a direct call FOR THIS TASK. The
  // server returns { dominance_status, note } where the note is honestly scoped to a single
  // observation (no DAG / statistical claim). POST by contract; a pure check, so retry-safe.
  planVerify(task: string) {
    return this.request('POST', '/api/v1/plan/verify', { body: { task }, idempotencyKey: true })
  }

  // --- F-proof (`bytevion prove`): a signed cost+quality proof on the user's OWN tasks ---
  // Run a dominance proof over a suite of prompts (a file the user supplies) or the last
  // `from_history_n` recorded chat prompts (chat/agent sessions), with `samples_per_task` repetitions per task, through the real
  // production dual-lane path (real execute_chat + the real verifier). The server returns a
  // byte_attest envelope whose payload is the PROOF document (per-task direct-vs-byte
  // cost/latency + the verifier quality STATE, the dominance pass-rate, never-worse count, n,
  // and the 95% CIs) and a `passed` flag the server sets false when n is below the floor or a
  // CI is too wide (with a `refusal_reason`). The CLI renders + verifies it; it never computes
  // the numbers itself. This DOES spend provider tokens (it really runs each task), so it is a
  // plain non-idempotent POST: never auto-replayed. At least one of `suite`/`fromHistory` is
  // sent; both are forwarded when present so the server can decide its source precedence.
  prove(opts: { suite?: unknown; fromHistory?: number; samples?: number } = {}, onRaw?: (text: string) => void) {
    const body: Record<string, unknown> = {}
    if (opts.suite !== undefined) body.suite = opts.suite
    if (typeof opts.fromHistory === 'number' && Number.isFinite(opts.fromHistory)) {
      body.from_history_n = opts.fromHistory
    }
    if (typeof opts.samples === 'number' && Number.isFinite(opts.samples)) body.samples_per_task = opts.samples
    return this.request('POST', '/api/v1/prove', { body, onRaw })
  }

  // --- F-proof recorder (`bytevion runs` / `record` / `run-diff`): the turn-level tool-I/O
  // RECORDER + counterfactual run-diff. Recording is server-side and ON by default, so these
  // are read/replay surfaces over the bundles the gateway already captures - the CLI never
  // records anything itself, it scopes/labels (record) and renders (runs / run-diff).
  //
  // runsList: the recorded run bundles for the org, newest first (the server applies its own
  // page default). GET is idempotent, so the resilient client retries it safely. `label` filters
  // to the bundles a `bytevion record --label <name>` run produced, which is how `record` finds
  // the bundle it just scoped without guessing on a time-window.
  runsList(opts: { label?: string; limit?: number } = {}) {
    const qs = new URLSearchParams()
    if (opts.label) qs.set('label', opts.label)
    if (typeof opts.limit === 'number' && Number.isFinite(opts.limit)) qs.set('limit', String(opts.limit))
    const suffix = qs.toString()
    return this.request('GET', `/api/v1/runs${suffix ? `?${suffix}` : ''}`)
  }

  // runDetail: one recorded bundle by id, with its ordered turns (each turn's selected alias,
  // finish reason, cost, latency, tool calls, and whether the tool results were captured so a
  // counterfactual replay can PIN them). GET, idempotent, retry-safe.
  runDetail(id: string) {
    return this.request('GET', `/api/v1/runs/${encodeURIComponent(id)}`)
  }

  // runDiff: a COUNTERFACTUAL replay of a recorded bundle under a different model / preset, with
  // the recorded tool results PINNED so the trajectory is held fixed and only the model/route
  // varies. The server returns the cost/latency deltas (with N-sample 95% CIs), the per-turn
  // breakdown, the tool-call-sequence divergence (0 = identical order + names), an output
  // similarity in 0..1, and the dominance verdict - plus the honest note that this is never
  // byte-exact. `samples` repeats the replay to tighten the CIs. This re-executes through the
  // real path (it spends provider tokens), so it is a plain non-idempotent POST: never replayed.
  // Exactly one of toModel / toPreset is the target; both are forwarded when present so the
  // server can decide precedence, and `samples` is only sent when supplied.
  runDiff(opts: { bundleId: string; toModel?: string; toPreset?: string; samples?: number }, onRaw?: (text: string) => void) {
    const body: Record<string, unknown> = { bundle_id: opts.bundleId }
    if (opts.toModel) body.to_model = opts.toModel
    if (opts.toPreset) body.to_preset = opts.toPreset
    if (typeof opts.samples === 'number' && Number.isFinite(opts.samples)) body.samples = opts.samples
    return this.request('POST', '/api/v1/run-diff', { body, onRaw })
  }

  cacheStats() {
    return this.request('GET', '/api/v1/cache/stats')
  }

  // --- billing (Wave 4: BCUs + the accrued bill + the savings certificate) ---
  // The published BCU rate card: the per-SKU BCU meter rates and the per-BCU price tier resolved
  // for the org's plan. GET is idempotent, so the resilient client retries it safely.
  billingRateCard() {
    return this.request('GET', '/api/v1/billing/rate-card')
  }

  // The current-period bill assembled from our immutable per-request customer_bill usage ledger:
  // {pass_through_usd, bcu_fee_usd, platform_fee_usd, value_share_usd, customer_bill_usd, currency,
  // status: "accrued"|"invoiced", razorpay_invoice_id?}. status is honestly "accrued" (metered,
  // not yet invoiced) whenever Razorpay billing is inert. GET, idempotent, retry-safe.
  billingBill() {
    return this.request('GET', '/api/v1/billing/bill')
  }

  // The savings certificate for the current period: {period, sample_size, savings_ci95,
  // quality_floor, excluded_traffic, signed_envelope}. The honest proof artifact behind the
  // savings number - the sample size, the 95% CI, the quality floor, the excluded (billed-but-
  // -not-credited) traffic, and the signed envelope head. GET, idempotent, retry-safe.
  billingCertificate() {
    return this.request('GET', '/api/v1/billing/certificate')
  }

  health() {
    return this.request('GET', '/api/v1/health')
  }

  // --- batch jobs ---
  batchList() {
    return this.request('GET', '/api/v1/batch/jobs')
  }

  batchSubmit(body: Record<string, unknown>, idempotencyKey?: string) {
    return this.request('POST', '/api/v1/batch/jobs', { body, idempotencyKeyValue: idempotencyKey })
  }

  batchGet(id: string) {
    return this.request('GET', `/api/v1/batch/jobs/${encodeURIComponent(id)}`)
  }

  batchRun(id: string) {
    return this.request('POST', `/api/v1/batch/jobs/${encodeURIComponent(id)}/run`, { body: {} })
  }

  // --- gateway (authenticated with a byte_sk_live_ key, not the control token) ---
  // The CLI is a Byte-aware harness: it stamps a stable session id (so the gateway's loop
  // sentinel and conversation futures can track the trajectory) and opts into gateway loop
  // short-circuiting (deterministic cached tool calls are satisfied server-side with a full
  // audit trace instead of a client round trip). Caller-provided metadata always wins.
  chat(byteKey: string, body: Record<string, unknown>, sessionId?: string) {
    const metadata = {
      ...(sessionId ? { byte_session: sessionId, byte_loop: 'gateway' } : {}),
      ...((body.metadata as Record<string, unknown> | undefined) ?? {}),
    }
    const nextBody = Object.keys(metadata).length ? { ...body, metadata } : body
    return this.request('POST', '/v1/chat/completions', { body: nextBody, auth: byteKey })
  }

  // Embeddings via the gateway, authenticated with a Byte key. Embeddings are pure
  // functions of their input, so the call opts into idempotent retry by default.
  embeddings(byteKey: string, body: Record<string, unknown>) {
    return this.request('POST', '/v1/embeddings', { body, auth: byteKey, idempotencyKey: true })
  }

  models(byteKey: string) {
    return this.request('GET', '/v1/models', { auth: byteKey })
  }

  probeMessages(byteKey: string) {
    return this.request('POST', '/v1/messages', {
      auth: byteKey,
      body: { model: 'byte-default', max_tokens: 1, messages: [{ role: 'user', content: 'ping' }] },
    })
  }

  // --- Server-Sent Events transport (shared by compare + the gateway streamers) ---
  // The connect phase goes through _send so it inherits the standard headers, abort
  // timeout, and a bounded retry on connect-only failures. Once the body starts
  // streaming we never replay: a partial stream cannot be safely re-requested, so any
  // mid-stream drop surfaces to the caller as-is. `auth` overrides the control token so
  // gateway streams authenticate with a byte_sk_live_ key instead.
  private async *_streamSse(
    path: string,
    body: Record<string, unknown>,
    opts: ByteApiOptions & { auth?: string } = {},
  ): AsyncGenerator<any> {
    const maxAttempts = Math.max(1, opts.maxRetries ?? this.defaults.maxRetries)
    const inactivityMs = opts.inactivityTimeoutMs ?? STREAM_INACTIVITY_MS

    // One controller drives the whole stream lifetime. Its signal is threaded into the fetch
    // (combined with the connect timeout in _send) so the inactivity watchdog can tear down a
    // stalled body. It is only ever aborted by the watchdog AFTER a successful connect, so the
    // connect phase still relies on the ordinary per-request timeout.
    const ac = new AbortController()

    // Connect phase: retry the open only. The POST has no idempotency key because a
    // partial stream must never be replayed, but a failed connect (no body yet) is safe
    // to re-open, so we retry network/timeout and transient statuses with the same backoff.
    let res: Response | undefined
    let lastError: ByteError | undefined
    for (let attempt = 0; attempt < maxAttempts; attempt++) {
      const { res: got, error } = await this._send('POST', path, {
        body,
        auth: opts.auth,
        timeoutMs: opts.timeoutMs,
        accept: 'text/event-stream',
        signal: ac.signal,
      })
      if (error) {
        lastError = this.transportError(error)
        // A local input fault (exit 2) never connects on a retry; surface it at once.
        if (lastError.exit !== 2 && attempt < maxAttempts - 1) {
          await delay(jitterDelay(attempt))
          continue
        }
        throw lastError
      }
      const response = got as Response
      if (!response.ok) {
        const t = await response.text().catch(() => '')
        let parsed: unknown = t
        try {
          parsed = JSON.parse(t)
        } catch {
          /* keep raw text */
        }
        const err = byteErrorFromResponse(parsed, response.status, response.statusText)
        const reqId = response.headers.get('x-request-id') || undefined
        if (reqId) (err as { requestId?: string }).requestId = reqId
        if (RETRYABLE_STATUS.has(response.status) && attempt < maxAttempts - 1) {
          lastError = err
          await delay(retryAfterMs(response, attempt))
          continue
        }
        throw err
      }
      res = response
      break
    }
    if (!res) throw lastError ?? new ByteError(`Cannot reach ${this.baseUrl}`, 'BYTE_API_OFFLINE', 5, 0)

    const reader = res.body?.getReader()
    if (!reader) return
    const decoder = new TextDecoder()
    let buffer = ''

    // Inactivity watchdog (BV-040). A timer that, on firing, both (a) aborts the controller so a
    // real fetch body tears down (freeing the socket) and (b) resolves a `stall` promise we race
    // every reader.read() against, so the read is bounded even when the body is not tied to the
    // abort signal. Every chunk re-arms it; only true silence (no chunk within inactivityMs)
    // trips it. We tell an inactivity stall (-> BYTE_API_TIMEOUT) apart from a genuine mid-stream
    // drop (which still propagates as-is, never replayed). The timer is unref'd so it cannot keep
    // the process alive on its own, and is always cleared in finally.
    let stalled = false
    let watchdog: ReturnType<typeof setTimeout> | undefined
    let onStall: (() => void) | undefined
    const STALL = Symbol('stall')
    const arm = (): void => {
      if (watchdog) clearTimeout(watchdog)
      if (inactivityMs <= 0 || !Number.isFinite(inactivityMs)) return
      watchdog = setTimeout(() => {
        stalled = true
        ac.abort()
        onStall?.()
      }, inactivityMs)
      // unref() is present on the Node timer object but not on the DOM type tsc resolves.
      ;(watchdog as { unref?: () => void }).unref?.()
    }
    // A promise that resolves to the STALL sentinel when the watchdog fires.
    const stallPromise = new Promise<typeof STALL>((resolve) => {
      onStall = () => resolve(STALL)
    })

    try {
      arm()
      for (;;) {
        let chunk: Awaited<ReturnType<typeof reader.read>>
        try {
          // Race the next read against the stall watchdog. Whichever settles first wins; a stall
          // surfaces as the STALL sentinel, a real reader rejection (a drop) propagates below.
          const outcome = await Promise.race([reader.read(), stallPromise])
          if (outcome === STALL) {
            throw new ByteError(
              `Stream from ${this.baseUrl} stalled (no data for ${Math.round(inactivityMs / 1000)}s)`,
              'BYTE_API_TIMEOUT',
              5,
            )
          }
          chunk = outcome
        } catch (err) {
          // The reader rejected. If our watchdog already marked the stream stalled, it was an
          // inactivity stall: surface a timeout the user can act on, not a raw abort. Any other
          // rejection is a real mid-stream drop (connection reset) and propagates as-is; a
          // partial stream is never replayed, exactly as before.
          if (err instanceof ByteError) throw err
          if (stalled) {
            throw new ByteError(
              `Stream from ${this.baseUrl} stalled (no data for ${Math.round(inactivityMs / 1000)}s)`,
              'BYTE_API_TIMEOUT',
              5,
            )
          }
          throw err
        }
        const { value, done } = chunk
        if (done) break
        arm() // a chunk arrived: reset the inactivity window
        buffer += decoder.decode(value, { stream: true })
        const parts = buffer.split('\n\n')
        buffer = parts.pop() ?? ''
        for (const part of parts) {
          for (const line of part.split('\n')) {
            const trimmed = line.trim()
            if (!trimmed.startsWith('data:')) continue
            const raw = trimmed.slice(5).trim()
            if (!raw || raw === '[DONE]') continue
            try {
              yield JSON.parse(raw)
            } catch {
              /* ignore non-JSON keepalives */
            }
          }
        }
      }
    } finally {
      if (watchdog) clearTimeout(watchdog)
      // Release the reader. On a stall/early-return the read lock is still held and the body is
      // unconsumed; cancel() frees both. Best-effort: a cancel on an already-closed/aborted body
      // can reject, which is irrelevant to the outcome we already decided.
      try {
        await reader.cancel()
      } catch {
        /* already closed/aborted */
      }
    }
  }

  // --- attachments (compare --attach): upload + readiness ---
  // Upload one local file as a chat/compare attachment. Multipart POST — the gateway reads
  // the bytes + original filename off the form — and the ONE non-JSON body in this client,
  // so it rides the shared transport via rawBody (fetch sets the multipart boundary header
  // itself). Returns the attachment row ({id, status: ready|extracting|failed, ...}). Not
  // auto-retried: re-posting bytes is a write (the server dedupes by content hash, but the
  // client stays conservative), and a failed upload must surface immediately so a compare
  // never dispatches doc-less.
  async uploadAttachment(filePath: string): Promise<any> {
    const form = new FormData()
    form.append('file', await openAsBlob(filePath), basename(filePath))
    return this.request('POST', '/api/v1/attachments', { rawBody: form })
  }

  // Poll one attachment row until extraction is READY, so a compare never dispatches with a
  // document a lane cannot see yet (the wrong-document incident class). Resolves with the
  // row on status==="ready". Throws a usage-class ByteError (exit 2) carrying the ROW's
  // error_code when the row reports status==="failed", and the designed
  // BYTE_ATTACHMENT_NOT_READY code when timeoutMs elapses first — loud and actionable,
  // never a silent skip. The id is encodeURIComponent'd so a hostile value can never
  // reshape the path onto a different resource (BV-041 pattern). `pollMs` exists for tests.
  async waitAttachmentReady(id: string | number, timeoutMs = 120_000, pollMs = 500): Promise<any> {
    const deadline = Date.now() + Math.max(0, timeoutMs)
    for (;;) {
      const row: any = await this.request('GET', `/api/v1/attachments/${encodeURIComponent(String(id))}`)
      const status = String(row?.status ?? '')
      if (status === 'ready') return row
      if (status === 'failed') {
        const code = String(row?.error_code || 'BYTE_ATTACHMENT_FAILED')
        throw new ByteError(
          `Attachment ${id} failed to extract (${code}). Re-upload the file or check its format.`,
          code,
          2,
        )
      }
      if (Date.now() >= deadline) {
        throw new ByteError(
          `Attachment ${id} was not ready within ${Math.round(timeoutMs / 1000)}s (status: ${status || 'unknown'}).`,
          'BYTE_ATTACHMENT_NOT_READY',
          2,
        )
      }
      await delay(pollMs)
    }
  }

  // --- compare (direct vs Byte): Server-Sent Events ---
  compareStream(body: Record<string, unknown>, opts: ByteApiOptions = {}): AsyncGenerator<any> {
    return this._streamSse('/api/v1/compare/chat', body, opts)
  }

  // --- gateway streaming (authenticated with a byte_sk_live_ key, not the control token) ---
  // Open a streaming chat completion on /v1/chat/completions and yield each parsed SSE
  // `data:` chunk (the OpenAI delta shape; the gateway emits `[DONE]` to terminate, which the
  // shared loop swallows). Command callers (run/integrate --verify-agentic) reassemble the
  // content + tool_calls deltas. The byte key authenticates; the control token is not used.
  streamChat(byteKey: string, body: Record<string, unknown>, opts: ByteApiOptions = {}): AsyncGenerator<any> {
    return this._streamSse('/v1/chat/completions', { ...body, stream: true }, { ...opts, auth: byteKey })
  }

  // Anthropic-style streaming variant on /v1/messages. Yields each parsed SSE event the
  // Messages API emits (message_start / content_block_delta / message_delta / message_stop).
  // Same byte-key auth; same never-replay-once-streaming contract.
  streamMessages(byteKey: string, body: Record<string, unknown>, opts: ByteApiOptions = {}): AsyncGenerator<any> {
    return this._streamSse('/v1/messages', { ...body, stream: true }, { ...opts, auth: byteKey })
  }
}

// The dynamic half of the active profile: the org optimization mode and the preset bound
// to the currently active key. Both come from the control plane, so this is best-effort:
// any fetch failure (offline, partial outage) resolves to undefined rather than throwing,
// so `config`/`env --show` still print the static profile instead of erroring out.
export async function resolveActiveKeyContext(
  api: ByteApi,
  profile: string,
): Promise<{ preset?: string; mode?: string }> {
  const out: { preset?: string; mode?: string } = {}
  try {
    const opt: any = await api.optShow()
    out.mode = (opt?.settings ?? opt)?.default_mode ?? undefined
  } catch {
    // mode stays undefined; the view renders "-"
  }
  try {
    const activePrefix = getByteKeyPrefix(profile)
    if (activePrefix) {
      const rows: any[] = await api.keysList()
      const match = Array.isArray(rows) ? rows.find((k) => k?.key_prefix === activePrefix) : undefined
      if (match?.preset) out.preset = String(match.preset)
    }
  } catch {
    // preset stays undefined; the view renders "-"
  }
  return out
}

// True when a keys-list row is a live, usable key: the server `active` flag is not explicitly
// false AND any `expires_at` it carries is still in the future. A row with no `active` field is
// treated as active (older rows predate the flag), and a missing/garbage `expires_at` is treated
// as no expiry rather than as expired, so the check never under-reports a usable key.
function keyRowActive(row: any): boolean {
  if (row?.active === false) return false
  const exp = row?.expires_at
  if (exp !== undefined && exp !== null) {
    const at = typeof exp === 'number' ? exp : Date.parse(String(exp))
    if (Number.isFinite(at) && at <= Date.now()) return false
  }
  return true
}

// Resolve whether the profile's active Byte key is configured and currently usable. A Byte key
// is org-scoped, not model-scoped, so this answers "is the profile's active key live right now"
// (which, combined with a model's org-level enabled flag, decides whether that model is servable
// under the key). `configured` is false when no key prefix is stored for the profile at all.
// `active` is true only when a keys-list row matches that prefix AND that row is live (see
// keyRowActive: not active===false, not past expires_at). Best-effort: on any API error it
// returns configured from the local prefix and active=false, so a caller's column degrades to
// "no"/"-" and never throws.
export async function resolveActiveKeyState(
  api: ByteApi,
  profile: string,
): Promise<{ configured: boolean; active: boolean; keyPrefix?: string }> {
  const keyPrefix = getByteKeyPrefix(profile)
  const configured = Boolean(keyPrefix)
  if (!configured) return { configured: false, active: false }
  try {
    const rows: any[] = await api.keysList()
    const match = Array.isArray(rows) ? rows.find((k) => k?.key_prefix === keyPrefix) : undefined
    return { configured: true, active: Boolean(match) && keyRowActive(match), keyPrefix }
  } catch {
    // Offline / outage: we still know a key is configured locally, but cannot confirm it is
    // live, so report it as not-active (never-worse: the column reads "no", never throws).
    return { configured: true, active: false, keyPrefix }
  }
}
