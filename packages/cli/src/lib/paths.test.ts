import assert from 'node:assert/strict'
import { mkdtempSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, test } from 'node:test'

import { ByteError } from './errors'

// paths.byteDir is the single chokepoint every IO command hits. The invariants under test:
//   BV-050  a BYTE_HOME pointing at a FILE (not a dir) raises a typed ByteError (exit 4,
//           BYTE_HOME_INVALID), never a raw fs EEXIST/errno.
//   BV-028  the dir's 0700 mode is applied UNCONDITIONALLY (on a pre-existing loose dir too),
//           so a stored token can never sit world-readable.
// Each case points BYTE_HOME at a throwaway location and re-requires the module so it re-reads env.

const savedHome = process.env.BYTE_HOME
let scratch: string

beforeEach(() => {
  scratch = mkdtempSync(join(tmpdir(), 'byte-paths-'))
})

afterEach(() => {
  if (savedHome === undefined) delete process.env.BYTE_HOME
  else process.env.BYTE_HOME = savedHome
  try {
    rmSync(scratch, { recursive: true, force: true })
  } catch {
    /* best effort */
  }
})

function freshPaths(): typeof import('./paths') {
  delete require.cache[require.resolve('./paths')]
  return require('./paths') as typeof import('./paths')
}

test('byteDir creates a missing home dir with 0700 (BV-028)', () => {
  const home = join(scratch, 'fresh-home')
  process.env.BYTE_HOME = home
  const { byteDir } = freshPaths()
  const dir = byteDir()
  assert.equal(dir, home)
  // On POSIX the mode is owner-only; on Windows chmod is a no-op, so only assert when modes apply.
  if (process.platform !== 'win32') {
    assert.equal(statSync(home).mode & 0o777, 0o700, 'a freshly created home is 0700')
  }
})

test('byteDir re-tightens a pre-existing loose home to 0700 every run (BV-028)', () => {
  const home = mkdtempSync(join(scratch, 'loose-'))
  process.env.BYTE_HOME = home
  // Loosen it as an older build / a bad umask might have left it.
  if (process.platform !== 'win32') {
    const { chmodSync } = require('node:fs') as typeof import('node:fs')
    chmodSync(home, 0o777)
    assert.equal(statSync(home).mode & 0o777, 0o777, 'precondition: dir is world-writable')
  }
  const { byteDir } = freshPaths()
  byteDir()
  if (process.platform !== 'win32') {
    assert.equal(statSync(home).mode & 0o777, 0o700, 'a pre-existing loose dir is re-tightened')
  }
})

test('byteDir throws a typed BYTE_HOME_INVALID (exit 4) when BYTE_HOME is a file, not raw EEXIST (BV-050)', () => {
  const file = join(scratch, 'not-a-dir')
  writeFileSync(file, 'i am a file')
  process.env.BYTE_HOME = file
  const { byteDir } = freshPaths()
  let caught: unknown
  try {
    byteDir()
    assert.fail('expected byteDir to throw on a file BYTE_HOME')
  } catch (err) {
    caught = err
  }
  // It must be our typed error, with the not-configured exit class and a stable code.
  assert.ok(caught instanceof ByteError, 'a ByteError was thrown, not a raw fs Error')
  const be = caught as ByteError
  assert.equal(be.code, 'BYTE_HOME_INVALID')
  assert.equal(be.exit, 4)
  // Crucially: no raw Node errno leaks into the message.
  assert.ok(!/EEXIST|errno/i.test(be.message), 'the message carries no raw errno')
  assert.match(be.message, /not a directory/i)
})

test('configPath / credentialsPath fail with the same typed error on a file BYTE_HOME (BV-050)', () => {
  const file = join(scratch, 'home-file')
  writeFileSync(file, 'x')
  process.env.BYTE_HOME = file
  const { configPath, credentialsPath } = freshPaths()
  for (const fn of [configPath, credentialsPath]) {
    assert.throws(fn, (err: unknown) => err instanceof ByteError && (err as ByteError).code === 'BYTE_HOME_INVALID')
  }
})
