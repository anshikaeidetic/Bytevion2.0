import assert from 'node:assert/strict'
import { createRequire } from 'node:module'
import path from 'node:path'
import { afterEach, beforeEach, test } from 'node:test'

// auth.ts constructs its own ByteApi and calls into ui/util/credentials/config. To drive the
// device-login loop deterministically we stub global fetch (the ByteApi transport seam) and
// inject lightweight stand-ins for the side-effecting collaborators into require.cache before
// auth.ts is loaded, so no spinners, sleeps, browser launches, or disk writes run in the test.

const localRequire = createRequire(__filename)

// --- captured state the stubs write into, reset per test ---
let fetchScript: Array<{ status: number; body: unknown; headers?: Record<string, string> }> = []
let fetchCalls: Array<{ url: string; method: string; headers: Record<string, string>; body?: string }> = []
let savedTokens: Array<{ profile: string; token: string; expiresAt?: number }> = []
let savedProfiles: Array<{ name: string; patch: any }> = []
let storedToken: string | undefined
let sleeps: number[] = []

const realFetch = globalThis.fetch
const realSetTimeout = globalThis.setTimeout

function jsonResponse(status: number, body: unknown, headers: Record<string, string> = {}): Response {
  return new Response(body === undefined ? '' : JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json', ...headers },
  })
}

// Inject a stub module so that `import x from './name'` inside auth.ts resolves to `exports`.
function stubModule(relativeToLib: string, exportsObj: Record<string, unknown>): void {
  const resolved = localRequire.resolve(path.join(__dirname, relativeToLib))
  localRequire.cache[resolved] = {
    id: resolved,
    filename: resolved,
    loaded: true,
    exports: exportsObj,
  } as NodeModule
}

function clearStub(relativeToLib: string): void {
  try {
    const resolved = localRequire.resolve(path.join(__dirname, relativeToLib))
    delete localRequire.cache[resolved]
  } catch {
    /* not loaded */
  }
}

beforeEach(() => {
  fetchScript = []
  fetchCalls = []
  savedTokens = []
  savedProfiles = []
  storedToken = 'existing-token'
  sleeps = []

  // ByteApi's internal retry backoff uses setTimeout; make it fire instantly so the
  // dropped-then-replayed approval retries without a real wall-clock wait. The device-loop
  // inter-poll waits go through the stubbed util.sleep (recorded in `sleeps`) instead.
  globalThis.setTimeout = ((fn: (...a: any[]) => void) => {
    fn()
    return 0 as any
  }) as any

  globalThis.fetch = (async (url: string, init: any) => {
    const headers: Record<string, string> = {}
    const h = init?.headers ?? {}
    for (const k of Object.keys(h)) headers[k.toLowerCase()] = h[k]
    fetchCalls.push({ url: String(url), method: init?.method ?? 'GET', headers, body: init?.body })
    const next = fetchScript.shift()
    if (!next) throw new Error('fetch called more times than scripted')
    return jsonResponse(next.status, next.body, next.headers)
  }) as unknown as typeof fetch

  // ui: no-op spinner/notes/logs.
  const spinner = { start() {}, stop() {} }
  stubModule('./ui', {
    note: async () => {},
    spinner: async () => spinner,
    theme: { bold: (s: string) => s, accent: (s: string) => s, ok: (s: string) => s },
    log: { success: async () => {}, info: async () => {}, warn: async () => {}, error: async () => {} },
  })
  // util: record sleeps instead of waiting; openBrowser is a no-op.
  stubModule('./util', {
    sleep: async (ms: number) => {
      sleeps.push(ms)
    },
    openBrowser: async () => {},
  })
  // credentials: capture writes; serve a controllable stored token.
  stubModule('./credentials', {
    setToken: (profile: string, token: string, expiresAt?: number) => {
      savedTokens.push({ profile, token, expiresAt })
    },
    getToken: () => storedToken,
  })
  // config: capture profile writes; provide minimal getters.
  stubModule('./config', {
    DEFAULT_DASHBOARD_URL: 'https://dash.test',
    getProfile: () => ({ dashboard_url: 'https://dash.test', email: 'old@test', org_name: 'OldOrg' }),
    setProfile: (name: string, patch: any) => {
      savedProfiles.push({ name, patch })
    },
  })
  // Drop any previously loaded copy of auth so it re-binds to the fresh stubs.
  clearStub('./auth')
})

afterEach(() => {
  globalThis.fetch = realFetch
  globalThis.setTimeout = realSetTimeout
  for (const m of ['./ui', './util', './credentials', './config', './auth']) clearStub(m)
})

// Load auth.ts AFTER the stubs are in place so its imports bind to them.
function loadAuth(): typeof import('./auth') {
  return localRequire(path.join(__dirname, './auth')) as typeof import('./auth')
}

test('device login polls immediately (no leading sleep) then signs in on the first approval', async () => {
  fetchScript = [
    { status: 200, body: { device_code: 'dc', user_code: 'WXYZ', verification_uri: 'https://v.test', interval: 5, expires_in: 600 } },
    { status: 200, body: { access_token: 'tok-1', user: { email: 'a@test' }, org: { id: 7, name: 'Acme' } } },
  ]
  const { deviceLogin } = loadAuth()
  const res = await deviceLogin({ baseUrl: 'https://api.test', profile: 'default' })
  assert.equal(res.email, 'a@test')
  assert.equal(res.org, 'Acme')
  // device/start + one device/token poll, and crucially no sleep happened before that poll.
  assert.equal(fetchCalls.length, 2)
  assert.equal(sleeps.length, 0, 'the first poll fires before any sleep')
  assert.equal(savedTokens[0].token, 'tok-1')
})

test('pending then approved: sleeps exactly once between the two polls', async () => {
  fetchScript = [
    { status: 200, body: { device_code: 'dc', user_code: 'WXYZ', verification_uri: 'https://v.test', interval: 5, expires_in: 600 } },
    { status: 400, body: { detail: 'authorization_pending' } },
    { status: 200, body: { access_token: 'tok-2', user: { email: 'b@test' }, org: { id: 1, name: 'Org' } } },
  ]
  const { deviceLogin } = loadAuth()
  await deviceLogin({ baseUrl: 'https://api.test', profile: 'p1' })
  assert.equal(sleeps.length, 1, 'one sleep between the pending poll and the approved poll')
  assert.equal(sleeps[0], 5000, 'sleep uses the server interval (5s), not a doubled value')
})

test('slow_down does NOT add a client-side interval bump (defers to the server cadence)', async () => {
  fetchScript = [
    { status: 200, body: { device_code: 'dc', user_code: 'WXYZ', verification_uri: 'https://v.test', interval: 5, expires_in: 600 } },
    { status: 400, body: { detail: 'slow_down' } },
    { status: 400, body: { detail: 'slow_down' } },
    { status: 200, body: { access_token: 'tok-3', user: { email: 'c@test' }, org: { id: 2, name: 'Org2' } } },
  ]
  const { deviceLogin } = loadAuth()
  await deviceLogin({ baseUrl: 'https://api.test', profile: 'p2' })
  // Every inter-poll sleep stays at the server interval; the old code bumped it +5s each time.
  assert.deepEqual(sleeps, [5000, 5000], 'no client-side slow-down doubling')
})

test('pending -> pending -> approved with a dropped-then-retried approved response replays via a stable Idempotency-Key', async () => {
  // The third poll (approved) is "dropped" the first time; the loop retries and gets the
  // replayed approved payload. All device/token polls must carry the same Idempotency-Key
  // so the backend can replay the consumed approval instead of returning expired_token.
  fetchScript = [
    { status: 200, body: { device_code: 'dc', user_code: 'WXYZ', verification_uri: 'https://v.test', interval: 1, expires_in: 600 } },
    { status: 400, body: { detail: 'authorization_pending' } },
    { status: 400, body: { detail: 'authorization_pending' } },
    // Approved, but the response is "dropped" en route: a retryable 503 the client retries.
    { status: 503, body: { error: { code: 'BYTE_BUSY' } } },
    // Backend replay: the same approved token comes back on retry.
    { status: 200, body: { access_token: 'tok-replayed', user: { email: 'd@test' }, org: { id: 3, name: 'Org3' } } },
  ]
  const { deviceLogin } = loadAuth()
  const res = await deviceLogin({ baseUrl: 'https://api.test', profile: 'p3' })
  assert.equal(res.email, 'd@test')
  assert.equal(savedTokens[0].token, 'tok-replayed')
  // Collect the Idempotency-Key from every device/token POST.
  const keys = fetchCalls
    .filter((c) => c.url.endsWith('/api/v1/auth/device/token'))
    .map((c) => c.headers['idempotency-key'])
  assert.ok(keys.length >= 4, 'several token polls including the retried approved one')
  assert.ok(keys.every((k) => k && k === keys[0]), 'one stable Idempotency-Key across the whole flow')
})

test('access_denied surfaces BYTE_AUTH_DENIED', async () => {
  fetchScript = [
    { status: 200, body: { device_code: 'dc', user_code: 'WXYZ', verification_uri: 'https://v.test', interval: 5, expires_in: 600 } },
    { status: 400, body: { detail: 'access_denied' } },
  ]
  const { deviceLogin } = loadAuth()
  await assert.rejects(() => deviceLogin({ baseUrl: 'https://api.test', profile: 'pd' }), (e: any) => e.code === 'BYTE_AUTH_DENIED')
})

test('expired_token surfaces BYTE_AUTH_EXPIRED', async () => {
  fetchScript = [
    { status: 200, body: { device_code: 'dc', user_code: 'WXYZ', verification_uri: 'https://v.test', interval: 5, expires_in: 600 } },
    { status: 400, body: { detail: 'expired_token' } },
  ]
  const { deviceLogin } = loadAuth()
  await assert.rejects(() => deviceLogin({ baseUrl: 'https://api.test', profile: 'pe' }), (e: any) => e.code === 'BYTE_AUTH_EXPIRED')
})

test('approved payload with token_expires_at persists the expiry', async () => {
  const expiresAt = Date.parse('2026-09-01T00:00:00Z')
  fetchScript = [
    { status: 200, body: { device_code: 'dc', user_code: 'WXYZ', verification_uri: 'https://v.test', interval: 5, expires_in: 600 } },
    { status: 200, body: { access_token: 'tok-exp', token_expires_at: '2026-09-01T00:00:00Z', user: { email: 'e@test' }, org: { id: 4, name: 'O' } } },
  ]
  const { deviceLogin } = loadAuth()
  const res = await deviceLogin({ baseUrl: 'https://api.test', profile: 'px' })
  assert.equal(res.expiresAt, expiresAt)
  assert.equal(savedTokens[0].expiresAt, expiresAt)
})

test('approved payload with only expires_in derives an absolute expiry', async () => {
  fetchScript = [
    { status: 200, body: { device_code: 'dc', user_code: 'WXYZ', verification_uri: 'https://v.test', interval: 5, expires_in: 600 } },
    { status: 200, body: { access_token: 'tok-rel', expires_in: 3600, user: { email: 'f@test' }, org: { id: 5, name: 'O' } } },
  ]
  const { deviceLogin } = loadAuth()
  const before = Date.now()
  const res = await deviceLogin({ baseUrl: 'https://api.test', profile: 'pr' })
  assert.ok(res.expiresAt && res.expiresAt >= before + 3500 * 1000, 'expiry is roughly now + 3600s')
})

test('approved payload with NO expiry info persists undefined (never invents a lifetime)', async () => {
  fetchScript = [
    { status: 200, body: { device_code: 'dc', user_code: 'WXYZ', verification_uri: 'https://v.test', interval: 5, expires_in: 600 } },
    { status: 200, body: { access_token: 'tok-none', user: { email: 'g@test' }, org: { id: 6, name: 'O' } } },
  ]
  const { deviceLogin } = loadAuth()
  const res = await deviceLogin({ baseUrl: 'https://api.test', profile: 'pn' })
  assert.equal(res.expiresAt, undefined)
  assert.equal(savedTokens[0].expiresAt, undefined)
})

test('renewLogin exchanges the stored token via cli/refresh and persists the new token + expiry', async () => {
  storedToken = 'old-token'
  fetchScript = [{ status: 200, body: { access_token: 'fresh-token', token_expires_at: '2026-12-01T00:00:00Z', user: { email: 'h@test' }, org: { name: 'NewOrg' } } }]
  const { renewLogin } = loadAuth()
  const res = await renewLogin({ baseUrl: 'https://api.test', profile: 'pq' })
  assert.equal(res.email, 'h@test')
  assert.equal(res.org, 'NewOrg')
  assert.equal(savedTokens[0].token, 'fresh-token')
  assert.equal(savedTokens[0].expiresAt, Date.parse('2026-12-01T00:00:00Z'))
  assert.match(fetchCalls[0].url, /\/api\/v1\/auth\/cli\/refresh$/)
  assert.equal(fetchCalls[0].headers.authorization, 'Bearer old-token')
})

test('renewLogin without a stored token throws BYTE_AUTH_REQUIRED', async () => {
  storedToken = undefined
  const { renewLogin } = loadAuth()
  await assert.rejects(() => renewLogin({ baseUrl: 'https://api.test', profile: 'pz' }), (e: any) => e.code === 'BYTE_AUTH_REQUIRED')
  assert.equal(fetchCalls.length, 0)
})

// --- K: silentRefresh (headless renewal used by BaseCommand) --------------------------

test('silentRefresh exchanges the stored token, persists it, and returns the fresh token', async () => {
  storedToken = 'stale-token'
  fetchScript = [{ status: 200, body: { access_token: 'renewed-token', token_expires_at: '2026-12-01T00:00:00Z' } }]
  const { silentRefresh } = loadAuth()
  const tok = await silentRefresh({ baseUrl: 'https://api.test', profile: 'pk' })
  assert.equal(tok, 'renewed-token')
  assert.equal(savedTokens[0].token, 'renewed-token')
  assert.equal(savedTokens[0].expiresAt, Date.parse('2026-12-01T00:00:00Z'))
  assert.match(fetchCalls[0].url, /\/api\/v1\/auth\/cli\/refresh$/)
  assert.equal(fetchCalls[0].headers.authorization, 'Bearer stale-token')
})

test('silentRefresh with no stored token resolves to undefined and makes no call (fall-through)', async () => {
  storedToken = undefined
  const { silentRefresh } = loadAuth()
  const tok = await silentRefresh({ baseUrl: 'https://api.test', profile: 'pk2' })
  assert.equal(tok, undefined)
  assert.equal(fetchCalls.length, 0, 'nothing to refresh, so no network call')
})

test('silentRefresh propagates a hard refresh failure (caller swallows it)', async () => {
  storedToken = 'stale-token'
  // A 401 on the refresh itself is non-retryable for a POST without idempotency: it throws,
  // and BaseCommand.attemptSilentRefresh catches it so the original error still surfaces.
  fetchScript = [{ status: 401, body: { error: { code: 'BYTE_AUTH', message: 'token revoked' } } }]
  const { silentRefresh } = loadAuth()
  await assert.rejects(() => silentRefresh({ baseUrl: 'https://api.test', profile: 'pk3' }), (e: any) => e.code === 'BYTE_AUTH')
  assert.equal(savedTokens.length, 0, 'a failed refresh persists nothing')
})

test('expiryFromPayload handles epoch seconds, epoch ms, ISO strings, and missing values', () => {
  const { expiryFromPayload } = loadAuth()
  const now = 1_000_000_000_000
  assert.equal(expiryFromPayload({ token_expires_at: 1_700_000_000 }), 1_700_000_000_000)
  assert.equal(expiryFromPayload({ token_expires_at: 1_700_000_000_000 }), 1_700_000_000_000)
  assert.equal(expiryFromPayload({ token_expires_at: '2026-01-01T00:00:00Z' }), Date.parse('2026-01-01T00:00:00Z'))
  assert.equal(expiryFromPayload({ expires_in: 100 }, now), now + 100_000)
  assert.equal(expiryFromPayload({}), undefined)
  assert.equal(expiryFromPayload(null), undefined)
})
