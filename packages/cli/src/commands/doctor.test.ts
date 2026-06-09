import assert from 'node:assert/strict'
import { test } from 'node:test'

import { OFFLINE_IN_DOCTOR_NEXT, canServe, compatStatus, nextFor, skewStatus, UPGRADE_INSTRUCTION, worstExit } from './doctor'

// Doctor's deep-health additions are pure decision functions over the probe results, so they
// test without a server. The command wires the api client to feed these; here we assert the
// math/logic and that each FAILED check carries an actionable next command. NEVER-WORSE:
// every "unknown/not reported" input must resolve to ok=true so a sparse server is never a
// failure.

// --- nextFor: actionable remediation from the shared friendly map ----------------------

test('nextFor maps BYTE_* codes to the same next commands the error panels use', () => {
  assert.equal(nextFor('BYTE_AUTH_REQUIRED'), 'bytevion login')
  assert.equal(nextFor('BYTE_KEY_REQUIRED'), 'bytevion keys create')
  assert.equal(nextFor('BYTE_API_OFFLINE'), 'bytevion doctor')
  assert.match(nextFor('BYTE_ALIAS_NOT_CONFIGURED'), /bytevion setup/)
  // Unknown code still yields a non-empty fallback (never leaves the user stuck).
  assert.ok(nextFor('BYTE_TOTALLY_UNKNOWN').length > 0)
})

// --- compatStatus ----------------------------------------------------------------------

test('compatStatus passes when major versions match', () => {
  const c = compatStatus('0.5.2', '0.9.0')
  assert.equal(c.ok, true)
  assert.match(c.detail, /compatible/)
})

test('compatStatus fails on a major mismatch and points at a real install line', () => {
  const older = compatStatus('1.4.0', '2.0.0')
  assert.equal(older.ok, false)
  // The remediation must be a runnable command, not the dead `bytevion upgrade` subcommand.
  assert.equal(older.next, UPGRADE_INSTRUCTION)
  assert.match(older.next ?? '', /npm i -g @bytevion\/cli/)
  assert.ok(!/bytevion upgrade/.test(older.next ?? ''))
  const newer = compatStatus('3.0.0', '2.1.0')
  assert.equal(newer.ok, false)
  assert.match(newer.next ?? '', /gateway|older CLI/)
})

test('compatStatus never fails when the server version is unreported (never-worse)', () => {
  const c = compatStatus('0.5.2', undefined)
  assert.equal(c.ok, true)
  assert.match(c.detail, /not reported/)
})

test('compatStatus tolerates non-numeric versions without failing', () => {
  const c = compatStatus('dev', 'nightly')
  assert.equal(c.ok, true)
})

// --- skewStatus ------------------------------------------------------------------------

test('skewStatus passes within the tolerance window', () => {
  const local = 1_000_000
  const c = skewStatus(local, local + 1_500) // server 1.5s ahead, |skew|=1500 < 5000
  assert.equal(c.ok, true)
  assert.match(c.detail, /within/)
})

test('skewStatus fails when the local clock is far ahead and tells you to sync', () => {
  const local = 1_000_000
  const c = skewStatus(local, local - 12_000) // local 12s ahead of server
  assert.equal(c.ok, false)
  assert.match(c.detail, /ahead/)
  assert.match(c.next ?? '', /clock/)
})

test('skewStatus fails when the local clock is far behind', () => {
  const local = 1_000_000
  const c = skewStatus(local, local + 30_000)
  assert.equal(c.ok, false)
  assert.match(c.detail, /behind/)
})

test('skewStatus skips (ok) when server time is unavailable (never-worse)', () => {
  assert.equal(skewStatus(Date.now(), undefined).ok, true)
  assert.equal(skewStatus(Date.now(), NaN).ok, true)
})

// --- canServe --------------------------------------------------------------------------

test('canServe passes with at least one real enabled model', () => {
  const c = canServe({ object: 'list', data: [{ id: 'gpt-4o' }, { id: 'byte-2-deepseek-chat' }] })
  assert.equal(c.ok, true)
  assert.match(c.detail, /2 enabled/)
})

test('canServe fails when the listing is only the synthetic auto placeholder', () => {
  // The gateway returns a lone byte-router-auto when NO alias is enabled.
  const c = canServe({ object: 'list', data: [{ id: 'byte-router-auto' }] })
  assert.equal(c.ok, false)
  assert.match(c.detail, /no enabled model/)
  assert.match(c.next ?? '', /bytevion setup/)
})

test('canServe fails on an empty listing', () => {
  const c = canServe({ object: 'list', data: [] })
  assert.equal(c.ok, false)
  assert.match(c.detail, /no models/)
})

test('canServe accepts a bare array shape too', () => {
  const c = canServe([{ id: 'claude-3' }])
  assert.equal(c.ok, true)
})

test('canServe passes when a real model sits alongside the auto placeholder', () => {
  const c = canServe({ data: [{ id: 'byte-router-auto' }, { id: 'gpt-4o-mini' }] })
  assert.equal(c.ok, true)
  assert.match(c.detail, /1 enabled/)
})

// --- BV-069: doctor derives its exit from the WORST failing check, not a blanket 4 ----------

test('worstExit returns 0 when every check passed', () => {
  assert.equal(worstExit([{ name: 'a', ok: true, detail: '' }, { name: 'b', ok: true, detail: '' }]), 0)
})

test('worstExit returns the single failing check exit code', () => {
  assert.equal(worstExit([{ name: 'auth', ok: false, detail: '', exitCode: 3 }]), 3)
  assert.equal(worstExit([{ name: 'cfg', ok: false, detail: '', exitCode: 4 }]), 4)
  assert.equal(worstExit([{ name: 'net', ok: false, detail: '', exitCode: 5 }]), 5)
})

test('worstExit picks offline (5) over not-configured (4) over auth (3) when several fail', () => {
  // An offline gateway AND a missing key AND a bad token: the user is fundamentally offline, so the
  // overall code is 5 (offline), letting a script distinguish it from a plain not-configured 4.
  const checks = [
    { name: 'API reachable', ok: false, detail: '', exitCode: 5 },
    { name: 'Gateway key', ok: false, detail: '', exitCode: 4 },
    { name: 'Authenticated', ok: false, detail: '', exitCode: 3 },
  ]
  assert.equal(worstExit(checks), 5)
})

test('worstExit prefers not-configured (4) over auth (3)', () => {
  assert.equal(worstExit([{ name: 'cfg', ok: false, detail: '', exitCode: 4 }, { name: 'auth', ok: false, detail: '', exitCode: 3 }]), 4)
})

test('worstExit defaults a code-less failing check to 4 (never-worse vs the old blanket 4)', () => {
  assert.equal(worstExit([{ name: 'x', ok: false, detail: '' }]), 4)
})

// --- BV-069: the offline-in-doctor remediation is NOT the circular "bytevion doctor" ----------

test('the offline-in-doctor next step is actionable and not self-referential', () => {
  assert.ok(!/bytevion doctor/.test(OFFLINE_IN_DOCTOR_NEXT), 'next step does not point back at doctor itself')
  assert.match(OFFLINE_IN_DOCTOR_NEXT, /network|base URL|config/i)
})
