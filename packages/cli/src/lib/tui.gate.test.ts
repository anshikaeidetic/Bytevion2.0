import assert from 'node:assert/strict'
import { afterEach, test } from 'node:test'

import { computeAscii, useInk } from './tui'

// Snapshot the process knobs useInk reads so each case can set a clean world and restore it.
const saved = {
  stdinTTY: process.stdin.isTTY,
  stdoutTTY: process.stdout.isTTY,
  columns: process.stdout.columns,
  env: { ...process.env },
}

function setWorld(opts: { stdin?: boolean; stdout?: boolean; columns?: number; env?: Record<string, string | undefined> }): void {
  Object.defineProperty(process.stdin, 'isTTY', { value: opts.stdin ?? true, configurable: true })
  Object.defineProperty(process.stdout, 'isTTY', { value: opts.stdout ?? true, configurable: true })
  Object.defineProperty(process.stdout, 'columns', { value: opts.columns ?? 120, configurable: true })
  // Clear the opt-out / CI / color env that useInk inspects, then apply overrides.
  for (const k of ['NO_COLOR', 'CI', 'BYTE_PLAIN', 'BYTE_TUI', 'BYTE_NO_MENU']) delete process.env[k]
  for (const [k, v] of Object.entries(opts.env ?? {})) {
    if (v === undefined) delete process.env[k]
    else process.env[k] = v
  }
}

afterEach(() => {
  Object.defineProperty(process.stdin, 'isTTY', { value: saved.stdinTTY, configurable: true })
  Object.defineProperty(process.stdout, 'isTTY', { value: saved.stdoutTTY, configurable: true })
  Object.defineProperty(process.stdout, 'columns', { value: saved.columns, configurable: true })
  for (const k of Object.keys(process.env)) if (!(k in saved.env)) delete process.env[k]
  Object.assign(process.env, saved.env)
})

test('useInk true on a wide, color-capable TTY with no opt-out', () => {
  setWorld({ stdin: true, stdout: true, columns: 120 })
  assert.equal(useInk(), true)
})

test('useInk false when stdout is not a TTY (piped)', () => {
  setWorld({ stdout: false })
  assert.equal(useInk(), false)
})

test('useInk false when stdin is not a TTY', () => {
  setWorld({ stdin: false })
  assert.equal(useInk(), false)
})

test('useInk false under CI', () => {
  setWorld({ env: { CI: '1' } })
  assert.equal(useInk(), false)
})

test('useInk false under NO_COLOR', () => {
  setWorld({ env: { NO_COLOR: '1' } })
  assert.equal(useInk(), false)
})

test('useInk false when the window is narrower than 80 columns', () => {
  setWorld({ columns: 70 })
  assert.equal(useInk(), false)
})

test('useInk false with BYTE_PLAIN=1, BYTE_TUI=0, or BYTE_NO_MENU=1', () => {
  setWorld({ env: { BYTE_PLAIN: '1' } })
  assert.equal(useInk(), false)
  setWorld({ env: { BYTE_TUI: '0' } })
  assert.equal(useInk(), false)
  setWorld({ env: { BYTE_NO_MENU: '1' } })
  assert.equal(useInk(), false)
})

test('useInk false when the JSON flag is set even on a good TTY', () => {
  setWorld({})
  assert.equal(useInk({ json: true }), false)
})

test('computeAscii true on bare win32 (no Windows Terminal / WSL)', () => {
  const savedPlatform = Object.getOwnPropertyDescriptor(process, 'platform')!
  Object.defineProperty(process, 'platform', { value: 'win32', configurable: true })
  delete process.env.WT_SESSION
  delete process.env.WSL_DISTRO_NAME
  delete process.env.TERM
  assert.equal(computeAscii(), true)
  // Windows Terminal sets WT_SESSION → unicode is safe.
  process.env.WT_SESSION = '1'
  assert.equal(computeAscii(), false)
  delete process.env.WT_SESSION
  Object.defineProperty(process, 'platform', savedPlatform)
})

test('computeAscii true on a dumb terminal regardless of platform', () => {
  const savedPlatform = Object.getOwnPropertyDescriptor(process, 'platform')!
  Object.defineProperty(process, 'platform', { value: 'linux', configurable: true })
  process.env.TERM = 'dumb'
  assert.equal(computeAscii(), true)
  delete process.env.TERM
  assert.equal(computeAscii(), false)
  Object.defineProperty(process, 'platform', savedPlatform)
})
