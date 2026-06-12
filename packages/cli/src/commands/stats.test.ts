import assert from 'node:assert/strict'
import { test } from 'node:test'

import { statsLines } from './stats'

// C10: the dashboard emits cache_hit_rate ALREADY as a 0-100 percent. The old render piped it
// through pct() (the ratio×100 formatter), so a 43% hit rate printed as "4300.0%"; and its
// fallback read a `hit_rate` key the cache endpoint never emits (the real key is
// overall_hit_rate, also 0-100), so the fallback path always rendered "-".

const hitRateLine = (lines: string[]): string => lines.find((l) => l.startsWith('Cache hit rate:'))!

test('stats renders a 0-100 cache_hit_rate verbatim: 43 → "43.0%", never ×100 again (C10)', () => {
  const lines = statsLines({ cache_hit_rate: 43 }, {})
  assert.equal(hitRateLine(lines), 'Cache hit rate: 43.0%')
  assert.ok(!lines.some((l) => l.includes('4300')), 'must not scale an already-percent value')
})

test('stats falls back to the cache endpoint key it actually emits, overall_hit_rate (C10)', () => {
  // The dead `hit_rate` key is ignored even when present; overall_hit_rate (0-100) renders as-is.
  const lines = statsLines({}, { overall_hit_rate: 17.5, hit_rate: 0.99 })
  assert.equal(hitRateLine(lines), 'Cache hit rate: 17.5%')
})

test('stats renders "-" when neither rate key is present (old-server safe)', () => {
  assert.equal(hitRateLine(statsLines({}, {})), 'Cache hit rate: -')
  // and never throws on fully-undefined payloads.
  assert.equal(hitRateLine(statsLines(undefined, undefined)), 'Cache hit rate: -')
})

test('stats keeps a real zero hit rate as "0.0%", not the missing-value dash', () => {
  assert.equal(hitRateLine(statsLines({ cache_hit_rate: 0 }, {})), 'Cache hit rate: 0.0%')
})

test('stats keeps the rest of the block intact (requests, savings, cost lines)', () => {
  const lines = statsLines({ total_requests: 12, savings_usd: 0.5, cost_byte_usd: 0.25 }, {})
  assert.equal(lines[0], 'Requests:       12')
  assert.ok(lines.some((l) => l.startsWith('Total savings:  $0.5000')), 'savings line renders via fmtUsd')
  assert.ok(lines.some((l) => l.startsWith('Cost (Byte):    $0.2500')), 'cost line renders via fmtUsd')
})
