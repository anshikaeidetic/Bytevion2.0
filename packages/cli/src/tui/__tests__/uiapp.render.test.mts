import assert from 'node:assert/strict'
import { test } from 'node:test'

import { render } from 'ink-testing-library'
import React from 'react'

import { UiApp } from '../../../dist/tui/components/UiApp.js'
import type { UiData } from '../../../dist/tui/contract.js'

// Runs against the COMPILED island (see home.render.test.mts for why).

const ANSI = /\[[0-9;]*m/g
const plain = (s: string | undefined): string => (s ?? '').replace(ANSI, '')

const data: UiData = {
  email: 'founder@byte.co',
  org: 'Bytevion',
  gateway: 'healthy',
  summary: {
    requests: 27,
    served: 1,
    discounted: 5,
    discountUsd: 0.0123,
    bill: 0.1506,
    savings: 0.0218,
    wouldHavePaid: 0.1724,
    tokensIn: 250_000,
    tokensOut: 30_000,
    contextTrimmed: 0,
  },
  savingsSeries: [0, 1, 2, 3],
  requests: [
    { id: '101', when: '06-12 19:30', model: 'byte-deepseek', status: 'success', latencyMs: 840, tokens: 9000, costUsd: 0.004, savedUsd: 0, provenance: 'discounted' },
    { id: '100', when: '06-12 19:29', model: 'byte-deepseek', status: 'success', latencyMs: 2, tokens: 0, costUsd: 0, savedUsd: 0.002, provenance: 'served:exact' },
  ],
  providers: [{ label: 'DeepSeek (native)', mode: 'byte_compatible', models: 12, status: 'ready' }],
  checks: [],
}

const ports = {
  refreshSummary: async () => ({ summary: data.summary, savingsSeries: data.savingsSeries, gateway: data.gateway }),
  refreshRequests: async () => data.requests,
  detailLines: async () => ['Request 101'],
  runChecks: async () => [{ name: 'gateway reachable', ok: true, detail: 'ready' }],
}

const el = (props: Record<string, unknown> = {}): React.ReactElement =>
  React.createElement(UiApp as any, { data, ports, ascii: false, plainColor: true, version: '0.9.0', onDone: () => {}, ...props })

test('UiApp Overview renders the honest stat cards', () => {
  const { lastFrame, unmount } = render(el())
  const out = plain(lastFrame())
  unmount()

  assert.match(out, /bytevion ui/)
  assert.match(out, /1:Overview/)
  assert.match(out, /Served \(cache\)/)
  assert.match(out, /1 \(3\.7%\)/)
  assert.match(out, /Discounted/)
  assert.match(out, /5 \(18\.5%\)/)
  assert.match(out, /Would have paid/)
  assert.match(out, /\$0\.1724/)
  assert.match(out, /provider discounts \$0\.0123 \(not Byte savings\)/)
})

test('UiApp Requests tab lists the live tail with provenance', async () => {
  const { lastFrame, stdin, unmount } = render(el())
  stdin.write('2')
  await new Promise((res) => setTimeout(res, 20))
  const out = plain(lastFrame())
  unmount()

  assert.match(out, /Live requests/)
  assert.match(out, /byte-deepseek/)
  assert.match(out, /discounted/)
  assert.match(out, /served:exact/)
})

test('UiApp Health tab runs checks on r', async () => {
  const { lastFrame, stdin, unmount } = render(el())
  stdin.write('4')
  await new Promise((res) => setTimeout(res, 20))
  stdin.write('r')
  await new Promise((res) => setTimeout(res, 30))
  const out = plain(lastFrame())
  unmount()

  assert.match(out, /Health/)
  assert.match(out, /gateway reachable/)
})
