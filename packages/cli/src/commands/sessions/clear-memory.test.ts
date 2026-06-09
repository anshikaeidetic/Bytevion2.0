import assert from 'node:assert/strict'
import { afterEach, beforeEach, test } from 'node:test'

import SessionsClearMemory from './clear-memory'

// P1-E (CLI half): the backend now returns {"deleted": {"session_memory": n}}; the command
// must read the displayed count from deleted.session_memory (not the old res.cleared).

interface Recorded {
  url: string
  method: string
  body?: any
}

const realFetch = globalThis.fetch
const savedEnv: Record<string, string | undefined> = {}
let calls: Recorded[]
let logs: string[]
let reply: () => { status: number; body: unknown }

function setEnv(k: string, v: string | undefined): void {
  if (!(k in savedEnv)) savedEnv[k] = process.env[k]
  if (v === undefined) delete process.env[k]
  else process.env[k] = v
}

beforeEach(() => {
  calls = []
  logs = []
  reply = () => ({ status: 200, body: {} })
  setEnv('BYTE_TOKEN', 'tok-test')
  setEnv('BYTE_BASE_URL', 'https://gw.example.test')
  setEnv('BYTE_NO_MENU', '1')
  globalThis.fetch = (async (url: any, init: any) => {
    calls.push({ url: String(url), method: init?.method ?? 'GET', body: init?.body ? JSON.parse(init.body) : undefined })
    const { status, body } = reply()
    return new Response(body === undefined ? '' : JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })
  }) as unknown as typeof fetch
})

afterEach(() => {
  globalThis.fetch = realFetch
  process.exitCode = 0 // oclif may set a non-zero exit code as a side effect; reset it.
  for (const [k, v] of Object.entries(savedEnv)) {
    if (v === undefined) delete process.env[k]
    else process.env[k] = v
  }
  for (const k of Object.keys(savedEnv)) delete savedEnv[k]
})

// Run the real oclif command, capturing what it writes to stdout (the human log path, not
// --json), so we can assert the displayed count.
async function runCapturingLog(argv: string[]): Promise<void> {
  const realWrite = process.stdout.write.bind(process.stdout)
  process.stdout.write = ((chunk: any) => {
    logs.push(String(chunk))
    return true
  }) as any
  try {
    await (SessionsClearMemory as any).run(argv)
  } finally {
    process.stdout.write = realWrite
  }
}

test('clear-memory reports the count from deleted.session_memory', async () => {
  reply = () => ({ status: 200, body: { deleted: { session_memory: 4 } } })
  await runCapturingLog(['sess_abc123', '--yes'])
  assert.equal(calls.length, 1)
  assert.equal(calls[0].method, 'POST')
  assert.equal(calls[0].url, 'https://gw.example.test/api/v1/session-memory/clear')
  assert.equal(calls[0].body.session_id, 'sess_abc123')
  const line = logs.join('\n')
  assert.match(line, /4 record\(s\)/)
})

test('clear-memory --all reports the deleted.session_memory count for all sessions', async () => {
  reply = () => ({ status: 200, body: { deleted: { session_memory: 11 } } })
  await runCapturingLog(['--all', '--yes'])
  assert.equal(calls[0].body.all, true)
  const line = logs.join('\n')
  assert.match(line, /all sessions/)
  assert.match(line, /11 record\(s\)/)
})

test('clear-memory omits the count when the backend does not report one', async () => {
  reply = () => ({ status: 200, body: { deleted: {} } })
  await runCapturingLog(['sess_x', '--yes'])
  const line = logs.join('\n')
  assert.match(line, /Cleared conversation memory for session sess_x\./)
  assert.ok(!/record\(s\)/.test(line), 'no parenthetical count when none reported')
})
