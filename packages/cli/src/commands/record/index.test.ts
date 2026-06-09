import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'
import { test } from 'node:test'

import { curateChildEnv, spawnAgent, type SpawnedChild, RUN_LABEL_ENV, SESSION_LABEL_ENV } from './index'

// ==========================================================================================
// BV-042: `record` forwarded the FULL process.env (incl. Byte's control token, gateway key, and
// provider keys) to an arbitrary wrapped agent - a token-exfiltration surface. curateChildEnv
// strips that sensitive set while keeping the ordinary OS env the agent needs.
// ==========================================================================================

const CTX = { label: 'nightly', runSessionId: 'rec-123' }

test('curateChildEnv DROPS the Byte control token and gateway key', () => {
  const out = curateChildEnv(
    { BYTE_TOKEN: 'ctl-secret', BYTE_API_KEY: 'byte_sk_live_secret', PATH: '/usr/bin' },
    CTX,
  )
  assert.equal(out.BYTE_TOKEN, undefined, 'control token must not reach the child')
  assert.equal(out.BYTE_API_KEY, undefined, 'gateway key must not reach the child')
  // The ordinary OS env the agent needs to actually run is preserved.
  assert.equal(out.PATH, '/usr/bin')
})

test('curateChildEnv DROPS generic provider secrets (*_API_KEY / *_SECRET / *_TOKEN / *_ACCESS_KEY / *_PASSWORD)', () => {
  const out = curateChildEnv(
    {
      OPENAI_API_KEY: 'sk-openai',
      ANTHROPIC_API_KEY: 'sk-anthropic',
      AWS_SECRET_ACCESS_KEY: 'aws-secret',
      AWS_ACCESS_KEY_ID: 'aws-id',
      GITHUB_TOKEN: 'ghp_x',
      DB_PASSWORD: 'hunter2',
      HOME: '/home/u',
    },
    CTX,
  )
  for (const k of ['OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'AWS_SECRET_ACCESS_KEY', 'AWS_ACCESS_KEY_ID', 'GITHUB_TOKEN', 'DB_PASSWORD']) {
    assert.equal(out[k], undefined, `${k} must be stripped`)
  }
  assert.equal(out.HOME, '/home/u', 'non-secret env preserved')
})

test('curateChildEnv KEEPS the gateway base URL and run/session label vars (allow-list wins)', () => {
  const out = curateChildEnv(
    {
      BYTE_BASE_URL: 'https://admin.bytevion.com',
      BYTE_RUN_SOMETHING: 'x',
      BYTE_SESSION_FOO: 'y',
      // A var that both matches the secret suffix AND the BYTE_RUN_ allow-prefix: the allow-list
      // must win so a legitimately-namespaced run var is not collateral-dropped.
      BYTE_RUN_TOKEN: 'keep-me',
    },
    CTX,
  )
  assert.equal(out.BYTE_BASE_URL, 'https://admin.bytevion.com')
  assert.equal(out.BYTE_RUN_SOMETHING, 'x')
  assert.equal(out.BYTE_SESSION_FOO, 'y')
  assert.equal(out.BYTE_RUN_TOKEN, 'keep-me')
})

test('curateChildEnv stamps THIS run\'s label + session id (overwriting any inherited value)', () => {
  const out = curateChildEnv({ [RUN_LABEL_ENV]: 'stale', [SESSION_LABEL_ENV]: 'stale' }, CTX)
  assert.equal(out[RUN_LABEL_ENV], 'nightly')
  assert.equal(out[SESSION_LABEL_ENV], 'nightly')
  assert.equal(out.BYTE_RUN_SESSION_ID, 'rec-123')
})

test('curateChildEnv drops a BYTE_*KEY control var while keeping plain BYTE_ vars', () => {
  const out = curateChildEnv({ BYTE_SIGNING_KEY: 'secret', BYTE_PLAIN: '1', BYTE_PROFILE: 'default' }, CTX)
  assert.equal(out.BYTE_SIGNING_KEY, undefined, 'a BYTE_*KEY is sensitive')
  assert.equal(out.BYTE_PLAIN, '1', 'a non-secret BYTE_ var is preserved')
  assert.equal(out.BYTE_PROFILE, 'default')
})

// ==========================================================================================
// BV-074: record orphaned its child on parent SIGTERM (no signal forwarding). spawnAgent now
// relays SIGINT/SIGTERM/SIGHUP to the child and resolves its exit code. Tested end to end with a
// REAL child process plus a fake for the relay/error paths.
// ==========================================================================================

// A fake child that records every signal kill() received and lets the test drive its lifecycle.
class FakeChild extends EventEmitter implements SpawnedChild {
  killed: Array<NodeJS.Signals | number> = []
  killReturns = true
  kill(signal?: NodeJS.Signals | number): boolean {
    this.killed.push(signal ?? 'SIGTERM')
    return this.killReturns
  }
  // EventEmitter.once already satisfies the SpawnedChild overloads.
}

test('spawnAgent forwards a parent SIGTERM to the child (no orphan) and tears the handler down', async () => {
  const child = new FakeChild()
  const before = process.listenerCount('SIGTERM')
  const p = spawnAgent('agent', ['run'], { PATH: process.env.PATH ?? '' }, () => child as unknown as SpawnedChild)

  // A handler was installed while the child runs.
  assert.equal(process.listenerCount('SIGTERM'), before + 1, 'SIGTERM handler registered during run')

  // Simulate Ctrl-C/termination on the PARENT: the registered handler must relay SIGTERM to the
  // child rather than leaving it orphaned.
  process.emit('SIGTERM')
  assert.deepEqual(child.killed, ['SIGTERM'], 'parent SIGTERM relayed to the child')

  // The child then exits from the signal; spawnAgent resolves a non-success code and removes its
  // handler so it never intercepts signals after the run.
  child.emit('exit', null, 'SIGTERM')
  const code = await p
  assert.equal(code, 1, 'signal-kill maps to exit 1')
  assert.equal(process.listenerCount('SIGTERM'), before, 'SIGTERM handler removed after the child settled')
})

test('spawnAgent escalates to SIGKILL when the soft signal relay is rejected', async () => {
  const child = new FakeChild()
  child.killReturns = false // the OS reports the soft kill was not delivered (unresponsive child)
  const p = spawnAgent('agent', [], { PATH: process.env.PATH ?? '' }, () => child as unknown as SpawnedChild)
  process.emit('SIGINT')
  assert.deepEqual(child.killed, ['SIGINT', 'SIGKILL'], 'a rejected soft kill escalates to SIGKILL')
  child.emit('exit', null, 'SIGKILL')
  await p
})

test('spawnAgent resolves a clean numeric exit code as-is', async () => {
  const child = new FakeChild()
  const p = spawnAgent('agent', [], {}, () => child as unknown as SpawnedChild)
  child.emit('exit', 7, null)
  assert.equal(await p, 7)
  // Handlers cleaned up on a normal exit too.
  assert.equal(process.listenerCount('SIGTERM'), 0)
})

test('spawnAgent surfaces ENOENT as a coded BYTE_RECORD_SPAWN usage error', async () => {
  const child = new FakeChild()
  const p = spawnAgent('nope', [], {}, () => child as unknown as SpawnedChild)
  const err: any = new Error('spawn nope ENOENT')
  err.code = 'ENOENT'
  child.emit('error', err)
  await assert.rejects(p, (e: any) => e.code === 'BYTE_RECORD_SPAWN' && e.exit === 2 && /command not found/.test(e.message))
})

test('spawnAgent END-TO-END: a real child receives the forwarded SIGTERM and is reaped', async () => {
  // A real node child that ignores SIGTERM-by-exit and instead loops, so it is only torn down
  // because spawnAgent relayed the signal. It traps SIGTERM, prints a marker, and exits 0 (proving
  // the forward reached a genuine OS process, not just a fake). On Windows SIGTERM is not a real
  // POSIX signal, so child.kill('SIGTERM') terminates the process abruptly; either way the child
  // MUST be reaped (not orphaned), which is the BV-074 invariant.
  const script = [
    "process.on('SIGTERM', () => { process.exit(0) })",
    // Keep alive so the ONLY way it ends is our forwarded signal.
    'setInterval(() => {}, 1000)',
    // Signal readiness so the parent does not race the listener registration.
    "process.stderr.write('ready')",
  ].join('; ')

  const p = spawnAgent(process.execPath, ['-e', script], { ...process.env })
  // Give the child a beat to install its SIGTERM handler, then forward a parent SIGTERM.
  await new Promise((r) => setTimeout(r, 250))
  process.emit('SIGTERM')
  const code = await p
  // POSIX: the child traps SIGTERM and exits 0. Windows: kill terminates it (non-zero / signal).
  // The load-bearing assertion is simply that the promise RESOLVED (the child was reaped, not
  // left running) and the exit code is a number.
  assert.equal(typeof code, 'number')
  if (process.platform !== 'win32') assert.equal(code, 0, 'POSIX child trapped the forwarded SIGTERM and exited cleanly')
})
