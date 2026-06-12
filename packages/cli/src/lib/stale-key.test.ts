import assert from 'node:assert/strict'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { afterEach, beforeEach, test } from 'node:test'

import { byteKeyMismatch, getProfileByteKey, setByteKey } from './credentials'

let home: string
const savedHome = process.env.BYTE_HOME
const savedKey = process.env.BYTE_API_KEY

beforeEach(() => {
  home = mkdtempSync(path.join(tmpdir(), 'byte-stale-key-'))
  process.env.BYTE_HOME = home
  delete process.env.BYTE_API_KEY
})

afterEach(() => {
  rmSync(home, { recursive: true, force: true })
  if (savedHome === undefined) delete process.env.BYTE_HOME
  else process.env.BYTE_HOME = savedHome
  if (savedKey === undefined) delete process.env.BYTE_API_KEY
  else process.env.BYTE_API_KEY = savedKey
})

test('byteKeyMismatch flags a divergent env key', () => {
  setByteKey('default', 'byte_sk_live_fresh')
  process.env.BYTE_API_KEY = 'byte_sk_live_stale'
  const mismatch = byteKeyMismatch('default')
  assert.ok(mismatch)
  assert.equal(mismatch.stored, 'byte_sk_live_fresh')
  assert.equal(mismatch.env, 'byte_sk_live_stale')
})

test('byteKeyMismatch silent when env and profile agree', () => {
  setByteKey('default', 'byte_sk_live_same')
  process.env.BYTE_API_KEY = 'byte_sk_live_same'
  assert.equal(byteKeyMismatch('default'), undefined)
})

test('byteKeyMismatch silent with no env override', () => {
  setByteKey('default', 'byte_sk_live_only')
  assert.equal(byteKeyMismatch('default'), undefined)
})

test('getProfileByteKey ignores the env override', () => {
  setByteKey('default', 'byte_sk_live_profile')
  process.env.BYTE_API_KEY = 'byte_sk_live_env'
  assert.equal(getProfileByteKey('default'), 'byte_sk_live_profile')
})
