import assert from 'node:assert/strict'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { afterEach, beforeEach, test } from 'node:test'

import { BaseCommand } from './base'
import { certificateView, fmtCi95, fmtExcluded, fmtPeriod } from './commands/certificate/index'
import { planIdOf } from './commands/plan/index'
import { keySuffix } from './lib/config'
import { ByteError } from './lib/errors'

// Round-1 QA campaign regression tests (CLI findings).
//
// BYTE-QA-0301  an auth rejection on the human path resolves with the documented exit code
//               instead of force-exiting while refresh handles are still closing
// BYTE-QA-0302  config/env show the key_prefix tail, matching keys list / status
// BYTE-QA-0604  the certificate renderer reads the object shapes the backend sends
// BYTE-QA-0701  planIdOf prefers the numeric plan_id and falls back to the plan_hash

class Probe extends BaseCommand {
  async run(): Promise<unknown> {
    return null
  }
}

function probe(): any {
  return new (Probe as any)([], { bin: 'bytevion' })
}

const realFetch = globalThis.fetch
const savedEnv: Record<string, string | undefined> = {}
let home: string

function setEnv(k: string, v: string | undefined): void {
  if (!(k in savedEnv)) savedEnv[k] = process.env[k]
  if (v === undefined) delete process.env[k]
  else process.env[k] = v
}

beforeEach(() => {
  home = mkdtempSync(path.join(tmpdir(), 'byte-qa1-'))
  setEnv('BYTE_HOME', home)
  setEnv('BYTE_NO_MENU', '1')
  setEnv('BYTE_TOKEN', undefined)
  setEnv('BYTE_API_KEY', undefined)
  setEnv('BYTE_BASE_URL', undefined)
})

afterEach(() => {
  globalThis.fetch = realFetch
  process.exitCode = 0
  rmSync(home, { recursive: true, force: true })
  for (const [k, v] of Object.entries(savedEnv)) {
    if (v === undefined) delete process.env[k]
    else process.env[k] = v
  }
  for (const k of Object.keys(savedEnv)) delete savedEnv[k]
})

// ======================================================================================
// BYTE-QA-0301: the human path of a 401/403 ByteError must RESOLVE with process.exitCode
// set (natural drain), never force-exit mid handle-close. The non-auth human path keeps
// the established throw-with-exit-code contract.
// ======================================================================================

test('QA-0301: a 401 auth rejection on the human path resolves and sets exit code 3', async () => {
  // A stored token makes the silent-refresh recovery run its real fetch path; the stubbed
  // 401 makes the refresh fail, which is exactly the revoked-session repro.
  writeFileSync(path.join(home, 'credentials.json'), JSON.stringify({ default: { token: 'tok-revoked' } }))
  globalThis.fetch = (async () =>
    new Response(JSON.stringify({ detail: 'BYTE_AUTH_INVALID' }), { status: 401, headers: { 'content-type': 'application/json' } })) as unknown as typeof fetch

  const cmd = probe()
  const realErr = process.stderr.write.bind(process.stderr)
  process.stderr.write = (() => true) as any
  try {
    const out = await cmd.catch(new ByteError('BYTE_AUTH_INVALID', 'BYTE_AUTH_INVALID', 3, 401))
    assert.equal(out, undefined)
    assert.equal(process.exitCode, 3)
  } finally {
    process.stderr.write = realErr
  }
})

test('QA-0301: a 403 rejection resolves the same way with its own exit code', async () => {
  const cmd = probe()
  const realErr = process.stderr.write.bind(process.stderr)
  process.stderr.write = (() => true) as any
  try {
    await cmd.catch(new ByteError('forbidden', 'BYTE_FORBIDDEN', 3, 403))
    assert.equal(process.exitCode, 3)
  } finally {
    process.stderr.write = realErr
  }
})

test('QA-0301: a non-auth ByteError on the human path still throws with its exit code', async () => {
  const cmd = probe()
  const realErr = process.stderr.write.bind(process.stderr)
  process.stderr.write = (() => true) as any
  try {
    await assert.rejects(
      () => cmd.catch(new ByteError('bad usage', 'BYTE_USAGE', 2)),
      (err: any) => (err.oclif?.exit ?? err.exitCode) === 2,
    )
  } finally {
    process.stderr.write = realErr
  }
})

// ======================================================================================
// BYTE-QA-0302: the profile view key suffix is the key_prefix tail (the identity keys
// list / status / profiles list display), never the secret tail.
// ======================================================================================

test('QA-0302: keySuffix reduces a full secret to the 24-char prefix before slicing', () => {
  const secret = 'byte_sk_test_aaaaaaaaaaabbbbbbbbbbbbbbbbbbbbb'
  const prefix = secret.slice(0, 24)
  assert.equal(keySuffix(secret), prefix.slice(-4))
  assert.notEqual(keySuffix(secret), secret.slice(-4))
})

test('QA-0302: keySuffix of a stored 24-char prefix is its own tail', () => {
  const prefix = 'byte_sk_test_aaaaaaaaaaa'
  assert.equal(prefix.length, 24)
  assert.equal(keySuffix(prefix), 'aaaa')
  assert.equal(keySuffix(undefined), undefined)
})

// ======================================================================================
// BYTE-QA-0604: the certificate renderer reads the object shapes the backend sends
// (period {start,end}, savings_ci95 {low_usd,high_usd}, excluded_traffic counts).
// ======================================================================================

test('QA-0604: fmtPeriod renders the {start, end} object and keeps the legacy string', () => {
  assert.equal(fmtPeriod({ start: '2026-06-01T00:00:00+00:00', end: '2026-07-02T00:00:00+00:00' }), 'Jun 1, 2026 - Jul 2, 2026')
  assert.equal(fmtPeriod('2026-06'), '2026-06')
  assert.equal(fmtPeriod(undefined), '-')
  assert.equal(fmtPeriod({}), '-')
})

test('QA-0604: fmtCi95 renders the USD-bound object and keeps the legacy percent pair', () => {
  assert.equal(fmtCi95({ mean_usd: 0.0028, low_usd: 0.0021, high_usd: 0.0035, half_width_usd: 0.0007 }), '[$0.0021, $0.0035]')
  // Null bounds (sample too small for a CI) stay visibly incomplete.
  assert.equal(fmtCi95({ mean_usd: 0.1, low_usd: null, high_usd: null, half_width_usd: null }), '[-, -]')
  assert.equal(fmtCi95([41.2, 58.4]), '[41.2%, 58.4%]')
})

test('QA-0604: fmtExcluded renders the per-reason counts and keeps the legacy share', () => {
  assert.equal(fmtExcluded({ unverified: 0, no_baseline: 0, estimated: 23, non_billable: 0 }), '23 requests (estimated 23)')
  assert.equal(fmtExcluded({ unverified: 5, no_baseline: 0, estimated: 25, non_billable: 0 }), '30 requests (unverified 5, estimated 25)')
  assert.equal(fmtExcluded({ unverified: 0, no_baseline: 0, estimated: 0, non_billable: 0 }), '0 requests')
  assert.equal(fmtExcluded(0.12), '12.0%')
})

test('QA-0604: certificateView renders the full backend payload with no dropped fields', () => {
  const view = certificateView({
    period: { start: '2026-06-01T00:00:00+00:00', end: '2026-07-02T00:00:00+00:00' },
    sample_size: 412,
    savings_ci95: { mean_usd: 0.0028, low_usd: 0.0021, high_usd: 0.0035, half_width_usd: 0.0007 },
    quality_floor: '0.7',
    excluded_traffic: { unverified: 0, no_baseline: 0, estimated: 23, non_billable: 0 },
    signed_envelope: { schema_version: 'byte.savings.certificate.v1', payload_sha256: '0011223344556677', key_fingerprint: 'kf_a' },
  })
  assert.equal(view.period, 'Jun 1, 2026 - Jul 2, 2026')
  assert.equal(view.savingsCi, '[$0.0021, $0.0035]')
  assert.equal(view.excludedTraffic, '23 requests (estimated 23)')
  assert.equal(view.qualityFloor, '70.0%')
  assert.notEqual(view.period, '-')
})

// ======================================================================================
// BYTE-QA-0701 (CLI side): planIdOf prefers the numeric plan_id the IR now exposes and
// still falls back to the plan_hash, both of which the execute route accepts.
// ======================================================================================

test('QA-0701: planIdOf prefers plan_id and falls back to plan_hash', () => {
  const hash = 'f'.repeat(64)
  assert.equal(planIdOf({ plan_id: 3, plan_hash: hash }), '3')
  assert.equal(planIdOf({ plan_hash: hash }), hash)
  assert.equal(planIdOf({ plan_id: undefined, plan_hash: hash }), hash)
})
