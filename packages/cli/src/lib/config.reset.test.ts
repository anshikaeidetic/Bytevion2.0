import assert from 'node:assert/strict'
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { afterEach, beforeEach, test } from 'node:test'

import { getToken, setByteKey } from './credentials'

// J: backup-on-corrupt + config reset. config.ts reads/writes real files under BYTE_HOME, so
// each case points BYTE_HOME at a throwaway dir and exercises the real module. The invariant
// under test: a wedged config/credentials file is NEVER clobbered; it is moved aside first.

let home: string
const savedHome = process.env.BYTE_HOME
const savedToken = process.env.BYTE_TOKEN
let stderr: string[] = []
const realStderrWrite = process.stderr.write.bind(process.stderr)

beforeEach(() => {
  home = mkdtempSync(path.join(tmpdir(), 'byte-reset-'))
  process.env.BYTE_HOME = home
  delete process.env.BYTE_TOKEN
  stderr = []
  process.stderr.write = ((c: any) => {
    stderr.push(typeof c === 'string' ? c : c.toString())
    return true
  }) as any
})

afterEach(() => {
  process.stderr.write = realStderrWrite
  rmSync(home, { recursive: true, force: true })
  if (savedHome === undefined) delete process.env.BYTE_HOME
  else process.env.BYTE_HOME = savedHome
  if (savedToken === undefined) delete process.env.BYTE_TOKEN
  else process.env.BYTE_TOKEN = savedToken
})

// A fresh require each test so loadConfig re-reads the env-pointed path (the module caches no
// state, but this keeps each case independent of import order).
function freshConfig(): typeof import('./config') {
  return require('./config') as typeof import('./config')
}

function corruptFiles(): string[] {
  return readdirSync(home).filter((f) => f.includes('.corrupt-'))
}

function backupFiles(): string[] {
  return readdirSync(home).filter((f) => f.includes('.bak-'))
}

test('loadConfig quarantines a corrupt config (never clobbers) and falls back to defaults', () => {
  const { loadConfig } = freshConfig()
  const cfgPath = path.join(home, 'config.json')
  writeFileSync(cfgPath, '{ this is not valid json ')
  const cfg = loadConfig()
  // Fell back to a usable default.
  assert.equal(cfg.current_profile, 'default')
  assert.ok(cfg.profiles.default)
  // The bad bytes were moved to a .corrupt-<ts> sidecar, not overwritten.
  const moved = corruptFiles()
  assert.equal(moved.length, 1, 'exactly one corrupt sidecar was written')
  assert.match(readFileSync(path.join(home, moved[0]), 'utf8'), /not valid json/)
  // The original path no longer holds the bad content (it was renamed away).
  assert.ok(!existsSync(cfgPath) || readFileSync(cfgPath, 'utf8') !== '{ this is not valid json ')
  // A warning was surfaced.
  assert.ok(stderr.join('').includes('unreadable'), 'a warning was printed')
})

test('loadConfig on a missing file is the normal first-run path: no warning, no backup', () => {
  const { loadConfig } = freshConfig()
  const cfg = loadConfig()
  assert.equal(cfg.current_profile, 'default')
  assert.equal(corruptFiles().length, 0)
  assert.equal(stderr.join(''), '')
})

test('credentials load quarantines a corrupt credentials file and reads as signed-out', () => {
  // setByteKey/getToken go through the same load(); a corrupt file must not throw.
  writeFileSync(path.join(home, 'credentials.json'), 'totally broken')
  // Re-require credentials fresh so its load() runs against the corrupt file.
  delete require.cache[require.resolve('./credentials')]
  delete require.cache[require.resolve('./config')]
  const creds = require('./credentials') as typeof import('./credentials')
  assert.equal(creds.getToken('default'), undefined, 'reads as signed-out, not a crash')
  assert.equal(corruptFiles().length, 1, 'the corrupt credentials file was quarantined')
  assert.ok(stderr.join('').includes('credentials'), 'the warning names credentials')
})

test('resetConfig() with no profile backs up then reinitializes the whole config', () => {
  const { setProfile, resetConfig, loadConfig } = freshConfig()
  setProfile('work', { base_url: 'https://gw.work.test', dashboard_url: 'https://d.work.test' })
  // A second profile and credentials exist.
  setByteKey('work', 'byte_sk_live_work')
  assert.ok(loadConfig().profiles.work)

  const res = resetConfig()
  assert.equal(res.scope, 'all')
  assert.ok(res.backup, 'a backup path was returned')
  assert.ok(existsSync(res.backup as string), 'the backup file exists on disk')
  assert.equal(backupFiles().length, 1)
  // The live config is back to a single blank default.
  const after = loadConfig()
  assert.deepEqual(Object.keys(after.profiles), ['default'])
  assert.equal(after.current_profile, 'default')
  // The backup preserved the pre-reset content (the work profile is recoverable).
  assert.match(readFileSync(res.backup as string, 'utf8'), /gw\.work\.test/)
})

test('resetConfig(profile) resets only that profile and keeps the others', () => {
  const { setProfile, resetConfig, getProfile, loadConfig } = freshConfig()
  setProfile('a', { base_url: 'https://a.test', dashboard_url: 'https://da.test', org_name: 'A-org' })
  setProfile('b', { base_url: 'https://b.test', dashboard_url: 'https://db.test', org_name: 'B-org' })

  const res = resetConfig('a')
  assert.equal(res.scope, 'profile')
  assert.equal(res.profile, 'a')
  // Profile a is wiped to defaults; b is untouched.
  assert.equal(getProfile('a').org_name, undefined)
  assert.equal(getProfile('b').org_name, 'B-org')
  assert.ok(loadConfig().profiles.b, 'the other profile survived')
})

test('resetConfig recovers from an already-corrupt config (gets back to a working default)', () => {
  const { resetConfig, loadConfig } = freshConfig()
  writeFileSync(path.join(home, 'config.json'), 'not json at all')
  const res = resetConfig()
  assert.equal(res.scope, 'all')
  // We can read a clean config afterward.
  const after = loadConfig()
  assert.equal(after.current_profile, 'default')
  assert.ok(after.profiles.default)
})

test('a renewed token still reads back after a corrupt config is quarantined (no data wedge)', () => {
  // Quarantining a corrupt config must not disturb credentials (separate file).
  delete require.cache[require.resolve('./credentials')]
  delete require.cache[require.resolve('./config')]
  const creds = require('./credentials') as typeof import('./credentials')
  creds.setToken('default', 'tok-keep')
  const { loadConfig } = require('./config') as typeof import('./config')
  writeFileSync(path.join(home, 'config.json'), '{ broken')
  loadConfig() // triggers quarantine
  assert.equal(getToken('default'), 'tok-keep', 'credentials are independent of the config quarantine')
})
