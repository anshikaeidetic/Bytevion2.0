import assert from 'node:assert/strict'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { afterEach, beforeEach, test } from 'node:test'

import { clearCredentials, getToken, getTokenExpiry, setByteKey, setToken } from './credentials'

// credentials.ts reads/writes a real JSON file under BYTE_HOME. Point that at a throwaway
// temp dir per test so the token + expiry round-trip is exercised against the real module
// with no global state leaking between cases.

let home: string
const savedHome = process.env.BYTE_HOME
const savedToken = process.env.BYTE_TOKEN

beforeEach(() => {
  home = mkdtempSync(path.join(tmpdir(), 'byte-creds-'))
  process.env.BYTE_HOME = home
  delete process.env.BYTE_TOKEN
})

afterEach(() => {
  rmSync(home, { recursive: true, force: true })
  if (savedHome === undefined) delete process.env.BYTE_HOME
  else process.env.BYTE_HOME = savedHome
  if (savedToken === undefined) delete process.env.BYTE_TOKEN
  else process.env.BYTE_TOKEN = savedToken
})

test('setToken persists the token and its expiry, and getTokenExpiry reads it back', () => {
  const expiresAt = Date.parse('2026-12-01T00:00:00Z')
  setToken('default', 'tok-1', expiresAt)
  assert.equal(getToken('default'), 'tok-1')
  assert.equal(getTokenExpiry('default'), expiresAt)
})

test('setToken without an expiry leaves it unknown (no invented lifetime)', () => {
  setToken('default', 'tok-2')
  assert.equal(getToken('default'), 'tok-2')
  assert.equal(getTokenExpiry('default'), undefined)
})

test('renewing a token without an expiry clears any previously stored expiry', () => {
  setToken('default', 'tok-old', Date.parse('2026-12-01T00:00:00Z'))
  assert.notEqual(getTokenExpiry('default'), undefined)
  // A renewal that does not report an expiry must not inherit the stale one.
  setToken('default', 'tok-new')
  assert.equal(getToken('default'), 'tok-new')
  assert.equal(getTokenExpiry('default'), undefined)
})

test('BYTE_TOKEN env overrides the stored token and suppresses expiry tracking', () => {
  setToken('default', 'tok-file', Date.parse('2026-12-01T00:00:00Z'))
  process.env.BYTE_TOKEN = 'tok-env'
  assert.equal(getToken('default'), 'tok-env')
  // The env token governs and has no locally tracked lifetime, so no nudge fires.
  assert.equal(getTokenExpiry('default'), undefined)
})

test('setToken preserves a sibling byte_key on the same profile', () => {
  setByteKey('default', 'byte_sk_live_x')
  setToken('default', 'tok-3', 123456)
  assert.equal(getToken('default'), 'tok-3')
  assert.equal(getTokenExpiry('default'), 123456)
  // byte_key untouched by the token write.
  const { getByteKey } = require('./credentials') as typeof import('./credentials')
  assert.equal(getByteKey('default'), 'byte_sk_live_x')
})

test('clearCredentials removes the token and its expiry for the profile', () => {
  setToken('default', 'tok-4', Date.parse('2026-12-01T00:00:00Z'))
  clearCredentials('default')
  assert.equal(getToken('default'), undefined)
  assert.equal(getTokenExpiry('default'), undefined)
})

test('a garbage non-numeric stored expiry reads back as undefined', () => {
  // Hand-write a malformed entry to prove getTokenExpiry tolerates bad data.
  const { writeFileSync } = require('node:fs') as typeof import('node:fs')
  writeFileSync(path.join(home, 'credentials.json'), JSON.stringify({ default: { token: 't', token_expires_at: 'soon' } }))
  assert.equal(getToken('default'), 't')
  assert.equal(getTokenExpiry('default'), undefined)
})
