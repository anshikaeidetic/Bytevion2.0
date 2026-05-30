import assert from 'node:assert/strict'
import { test } from 'node:test'

import { render } from 'ink-testing-library'
import React from 'react'

import { Home } from '../../../dist/tui/components/Home.js'
import type { HomeData } from '../../../dist/tui/contract.js'

// Ink (and its yoga-layout dependency) ship native ESM with top-level await, which tsx's CJS
// transform cannot handle. So this render test runs on Node's native runner against the COMPILED
// island (real ESM, loaded untouched) — `npm run build` must precede it, which `npm test` does.
// JSX is avoided via React.createElement so Node's type-stripping is enough; no transform needed.

const ANSI = /\[[0-9;]*m/g
const plain = (s: string | undefined): string => (s ?? '').replace(ANSI, '')

const data: HomeData = {
  email: 'founder@byte.co',
  org: 'Bytevion',
  providers: 2,
  models: 14,
  byteKeyMasked: 'byte_sk_live_abcd...wxyz',
  gateway: 'healthy',
  savingsSeries: [1, 3, 2, 6, 4, 8, 5],
  savedTotal: 12.5,
  tokensTotal: 1_200_000,
  hitRate: 0.42,
}

const el = (props: Record<string, unknown>): React.ReactElement =>
  React.createElement(Home as any, { onDone: () => {}, version: '0.3.0', ...props })

test('Home (unicode) renders brand, identity, masked key, gateway dot, and sparkline', () => {
  const { lastFrame, unmount } = render(el({ signedIn: true, data, ascii: false, plainColor: false }))
  const out = plain(lastFrame())
  unmount()

  assert.match(out, /BYTE/) // gradient wordmark (contiguous after stripping ANSI)
  assert.match(out, /optimization gateway/)
  assert.match(out, /founder@byte\.co/)
  assert.match(out, /Bytevion/)
  assert.match(out, /2 connected/)
  assert.match(out, /14 models/)
  assert.match(out, /byte_sk_live_abcd\.\.\.wxyz/)
  assert.ok(out.includes('●'), 'gateway dot glyph present')
  assert.match(out, /healthy/)
  assert.ok(/[▁▂▃▄▅▆▇█]/.test(out), 'unicode sparkline present')
  assert.match(out, /saved/)
  assert.match(out, /Set up Byte/) // quick-actions menu
})

test('Home (ascii) swaps glyphs: classic dot + ascii sparkline, still shows the key', () => {
  const { lastFrame, unmount } = render(el({ signedIn: true, data, ascii: true, plainColor: true }))
  const out = plain(lastFrame())
  unmount()

  assert.match(out, /BYTE/)
  assert.match(out, /byte_sk_live_abcd\.\.\.wxyz/)
  assert.match(out, /healthy/)
  assert.ok(out.includes('[*]'), 'ascii gateway glyph present')
  assert.ok(!/[▁▂▃▄▅▆▇█●]/.test(out), 'no unicode glyphs in ascii mode')
  assert.ok(/[.:\-=+*#]/.test(out), 'ascii sparkline ramp present')
})

test('Home signed-out shows "not signed in" and a Sign in action', () => {
  const signedOut: HomeData = { gateway: 'unknown', savingsSeries: [], savedTotal: 0, tokensTotal: 0 }
  const { lastFrame, unmount } = render(el({ signedIn: false, data: signedOut, ascii: false, plainColor: false }))
  const out = plain(lastFrame())
  unmount()
  assert.match(out, /not signed in/)
  assert.match(out, /Sign in/)
})

// --- simulated keypresses ---
const ENTER = '\r'
const DOWN = '[B'
const tick = (): Promise<void> => new Promise((r) => setTimeout(r, 60))

test('keypress: Enter on the default action resolves {status:"action"}', async () => {
  let result: any
  const { stdin, unmount } = render(
    el({ signedIn: true, data, ascii: false, plainColor: false, onDone: (r: any) => (result = r) }),
  )
  await tick()
  stdin.write(ENTER) // default focus is "Set up Byte" for a signed-in user
  await tick()
  unmount()
  assert.equal(result.status, 'action')
  assert.equal(result.commandId, 'setup')
  assert.deepEqual(result.argv, [])
})

test('keypress: Down then Enter moves the cursor to the next action', async () => {
  let result: any
  const { stdin, unmount } = render(
    el({ signedIn: true, data, ascii: false, plainColor: false, onDone: (r: any) => (result = r) }),
  )
  await tick()
  stdin.write(DOWN) // setup -> providers:add
  await tick()
  stdin.write(ENTER)
  await tick()
  unmount()
  assert.equal(result.status, 'action')
  assert.equal(result.commandId, 'providers:add')
})

test('keypress: "q" quits with {status:"exit"}', async () => {
  let result: any
  const { stdin, unmount } = render(
    el({ signedIn: true, data, ascii: false, plainColor: false, onDone: (r: any) => (result = r) }),
  )
  await tick()
  stdin.write('q')
  await tick()
  unmount()
  assert.equal(result.status, 'exit')
})

test('keypress: selecting "Run a test prompt" collects a prompt arg before resolving', async () => {
  let result: any
  const { stdin, lastFrame, unmount } = render(
    el({ signedIn: true, data, ascii: false, plainColor: false, onDone: (r: any) => (result = r) }),
  )
  await tick()
  // setup -> providers:add -> keys:create -> integrate -> run  (4 downs)
  for (let i = 0; i < 4; i++) {
    stdin.write(DOWN)
    await tick()
  }
  stdin.write(ENTER) // enter the run action -> input phase
  await tick()
  assert.match(plain(lastFrame()), /Prompt/) // now showing the prompt input
  stdin.write(ENTER) // empty submit falls back to the default prompt
  await tick()
  unmount()
  assert.equal(result.status, 'action')
  assert.equal(result.commandId, 'run')
  assert.deepEqual(result.argv, ['hello from byte'])
})
