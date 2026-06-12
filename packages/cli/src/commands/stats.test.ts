import assert from 'node:assert/strict'
import { test } from 'node:test'

import { statsLines } from './stats'

// C10: the dashboard emits cache_hit_rate ALREADY as a 0-100 percent. The old render piped it
// through pct() (the ratio×100 formatter), so a 43% hit rate printed as "4300.0%"; and its
// fallback read a `hit_rate` key the cache endpoint never emits (the real key is
// overall_hit_rate, also 0-100), so the fallback path always rendered "-".
//
// Ground truth: the rate now rides the "Served (cache)" line - served means answered WITHOUT
// a provider call - and provider discounts get their own line, never folded into savings.

const servedLine = (lines: string[]): string => lines.find((l) => l.startsWith('Served (cache):'))!

test('stats renders a 0-100 cache_hit_rate verbatim: 43 → "43.0%", never ×100 again (C10)', () => {
  const lines = statsLines({ cache_hit_rate: 43 }, {})
  assert.ok(servedLine(lines).endsWith('hit rate 43.0%'))
  assert.ok(!lines.some((l) => l.includes('4300')), 'must not scale an already-percent value')
})

test('stats falls back to the cache endpoint key it actually emits, overall_hit_rate (C10)', () => {
  // The dead `hit_rate` key is ignored even when present; overall_hit_rate (0-100) renders as-is.
  const lines = statsLines({}, { overall_hit_rate: 17.5, hit_rate: 0.99 })
  assert.ok(servedLine(lines).endsWith('hit rate 17.5%'))
})

test('stats renders "-" when neither rate key is present (old-server safe)', () => {
  assert.ok(servedLine(statsLines({}, {})).endsWith('hit rate -'))
  // and never throws on fully-undefined payloads.
  assert.ok(servedLine(statsLines(undefined, undefined)).endsWith('hit rate -'))
})

test('stats keeps a real zero hit rate as "0.0%", not the missing-value dash', () => {
  assert.ok(servedLine(statsLines({ cache_hit_rate: 0 }, {})).endsWith('hit rate 0.0%'))
})

test('stats shows served counts and the provider-discount surface', () => {
  const lines = statsLines(
    { total_requests: 27, served_from_cache: 1, provider_discounted: 5, provider_cached_discount_usd: 0.0123, would_have_paid_usd: 0.21 },
    {},
  )
  assert.ok(servedLine(lines).startsWith('Served (cache): 1 of 27'))
  assert.ok(lines.some((l) => l.startsWith('Provider disc.: 5 requests · $0.0123 (provider pricing, not Byte savings)')))
  assert.ok(lines.some((l) => l.startsWith('Would have paid: $0.2100')))
})

test('stats keeps the rest of the block intact (requests, savings, cost lines)', () => {
  const lines = statsLines({ total_requests: 12, savings_usd: 0.5, cost_byte_usd: 0.25 }, {})
  assert.equal(lines[0], 'Requests:       12')
  assert.ok(lines.some((l) => l.startsWith('Total savings:  $0.5000')), 'savings line renders via fmtUsd')
  assert.ok(lines.some((l) => l.startsWith('Cost (Byte):    $0.2500')), 'cost line renders via fmtUsd')
})
