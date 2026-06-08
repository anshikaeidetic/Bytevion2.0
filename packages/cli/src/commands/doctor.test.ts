import assert from 'node:assert/strict'
import { test } from 'node:test'

import { canServe, compatStatus, nextFor, skewStatus, UPGRADE_INSTRUCTION } from './doctor'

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
