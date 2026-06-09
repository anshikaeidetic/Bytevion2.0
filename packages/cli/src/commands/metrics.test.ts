import assert from 'node:assert/strict'
import { test } from 'node:test'

import { cacheLabel, metricsJson } from './metrics'
import { explainJson } from './explain'

// BV-020: the metrics cache line printed `tier=<cache.layer>` unconditionally, so it read
// "tier=hit" even on a request whose authoritative cache_hit field was false. cacheLabel now
// reconciles the label from cache_hit, exactly as the `requests` view does.
// BV-047: metrics --json and explain --json used to return the SAME raw requestDetail (byte-
// identical). metricsJson / explainJson project distinct, command-specific views.

// --- BV-020: cache label reconciled from the authoritative cache_hit field ---

test('cacheLabel shows a MISS when cache_hit is false even if a layer was probed', () => {
  // The exact contradiction from the report: cache.layer='hit'-ish but cache_hit:false.
  const d = { cache: { layer: 'semantic' }, cache_hit: false, cache_savings_usd: 0 }
  const label = cacheLabel(d)
  assert.match(label, /miss/i)
  assert.ok(!/^hit/.test(label), 'a false cache_hit never renders as a leading "hit"')
  // The probed layer is still surfaced, but clearly as a probe, not a hit.
  assert.match(label, /probed semantic/)
})

test('cacheLabel shows a HIT (with its type) when cache_hit is true', () => {
  assert.match(cacheLabel({ cache_hit: true, cache_hit_type: 'exact' }), /hit \(exact\)/)
  // Falls back to the layer name for the hit type when cache_hit_type is absent.
  assert.match(cacheLabel({ cache_hit: true, cache: { layer: 'semantic' } }), /hit \(semantic\)/)
  // Bare hit with nothing else.
  assert.match(cacheLabel({ cache_hit: true }), /hit \(hit\)/)
})

test('cacheLabel reads a plain miss with no probed layer as just "miss"', () => {
  assert.equal(cacheLabel({ cache_hit: false }), 'miss')
  assert.equal(cacheLabel({}), 'miss')
  // A layer literally named 'miss' is not surfaced as a probe.
  assert.equal(cacheLabel({ cache_hit: false, cache: { layer: 'miss' } }), 'miss')
})

// --- BV-047: metrics --json projects a distinct, command-specific summary view ---

function detail(): any {
  return {
    id: 1546,
    routed_model: 'byte-2-deepseek-v4-flash',
    requested_model: 'auto',
    cost: { raw_usd: 0.01, byte_usd: 0.004, savings_usd: 0.006, savings_pct: 60 },
    tokens: { in: 1200, out: 300, cached_in: 100 },
    latency: { total_ms: 800, ttft_ms: 120, saved_ms: 50 },
    cache: { layer: 'semantic' },
    cache_hit: false,
    quality_gate_state: 'passed',
    dominance_status: 'dominant',
    // billing fields (request_out-shaped)
    bcu_total: 12,
    bcu_fee_usd: 0.002,
    customer_bill_usd: 0.006,
    pass_through_usd: 0.004,
    // forensic per-layer block (explain owns this; metrics must NOT carry it)
    layers: [{ label: 'routing', status: 'applied', cost_delta_usd: -0.003, latency_delta_ms: -20, tokens_delta: 0 }],
    tools_before: 5,
    tools_after: 3,
  }
}

test('metricsJson projects the cost/latency/quality summary, with the reconciled cache label', () => {
  const m = metricsJson(detail())
  assert.equal(m.id, 1546)
  assert.equal(m.model, 'byte-2-deepseek-v4-flash')
  assert.equal(m.requested_model, 'auto')
  assert.equal(m.savings_usd, 0.006)
  assert.equal(m.savings_pct, 60)
  assert.equal(m.raw_cost_usd, 0.01)
  assert.equal(m.byte_cost_usd, 0.004)
  assert.equal(m.tokens_in, 1200)
  assert.equal(m.tokens_out, 300)
  assert.equal(m.latency_ms, 800)
  assert.equal(m.cache_hit, false)
  assert.match(m.cache_label, /miss/)
  assert.equal(m.quality_gate_state, 'passed')
  assert.equal(m.dominance_status, 'dominant')
  // metrics is the SUMMARY view: it must NOT carry the per-layer signed-delta forensic block.
  assert.equal((m as any).layers, undefined)
  assert.equal((m as any).reconciliation, undefined)
})

// --- BV-047: metrics --json and explain --json are NO LONGER byte-identical ---

test('metricsJson and explainJson over the SAME detail produce DIFFERENT shapes (BV-047)', () => {
  const d = detail()
  const m = metricsJson(d)
  const e = explainJson(d)
  // They are not the same object/shape.
  assert.notDeepEqual(m, e)
  // explain carries the per-layer forensic block; metrics does not.
  assert.ok(Array.isArray((e as any).layers), 'explain --json has a layers array')
  assert.equal((m as any).layers, undefined, 'metrics --json has no layers array')
  // explain carries the reconciliation block; metrics does not.
  assert.ok((e as any).reconciliation, 'explain --json has a reconciliation block')
  assert.equal((m as any).reconciliation, undefined)
  // metrics carries the reconciled cache label; explain (forensic) carries tools/timings instead.
  assert.ok('cache_label' in m, 'metrics --json carries cache_label')
  assert.ok((e as any).tools, 'explain --json carries the tools-gated block')
})

test('explainJson projects the route, layers, reconciliation, timings, completion and tools', () => {
  const e = explainJson(detail())
  assert.equal(e.route.alias, 'byte-2-deepseek-v4-flash')
  assert.equal(e.layers.length, 1)
  assert.equal(e.layers[0].label, 'routing')
  assert.equal(e.layers[0].cost_delta_usd, -0.003)
  assert.equal(e.tools.sent, 5)
  assert.equal(e.tools.forwarded, 3)
  assert.equal(e.tools.gated, 2)
  assert.equal(e.completion.finish_reason, '-') // not present in the fixture
})
