import assert from 'node:assert/strict'
import { test } from 'node:test'

import { inspectJson, inspectLines } from './inspect'

process.env.BYTE_PLAIN = '1'

// A post-0107 server detail: typed layers, forensics block, cache provenance, residual.
const NEW_DETAIL = {
  id: 1429,
  status: 'success',
  routed_model: 'byte-deepseek',
  raw_cost_usd: 0.0042,
  byte_cost_usd: 0.0031,
  savings_usd: 0.0011,
  routing_savings_usd: 0,
  compression_savings_usd: 0.0011,
  cache_savings_usd: 0,
  runtime_savings_usd: 0,
  unattributed_savings_usd: 0,
  provider_cached_discount_usd: 0.00012,
  provider_cached_tokens: 800,
  context_trimmed_tokens: 0,
  context_trim_source: '',
  savings_status: 'verified',
  confidence_state: 'calibrated',
  confidence_score: 0.93,
  repair_attempts: 1,
  repair_status: 'repaired',
  tokens_in: 5000,
  tokens_out: 120,
  layers: [
    { label: 'compression', status: 'compressed', unit: 'usd', informational: false, cost_delta_usd: 0.0011, latency_delta_ms: 0, tokens_delta: 0 },
    { label: 'prefix_immutability', status: 'immutable', unit: 'size', informational: true, cost_delta_usd: 0, latency_delta_ms: 0, tokens_delta: 2400 },
  ],
  forensics: {
    agentic_carveout: true,
    mutations: { style_mutations: [], injected_system_prompts: [], content_risk: [] },
    cache: {
      served_from_cache: false,
      response_reuse_kind: '',
      provider_cached_tokens: 800,
      provider_cached_discount_usd: 0.00012,
      kv_plan_overlap_tokens: 1900,
      kv_plan_overlap_rate: 0.41,
    },
  },
  residual: { attributed_total_usd: 0.0011, measured_total_usd: 0.0011, unattributed_usd: 0 },
  stage_timings_json: { planning_ms: 12, provider_call_ms: 840 },
}

const TRACE = {
  receipts: [
    { verifier_type: 'structure', claim_id: 'c1', passed: true, score: 0.98 },
    { verifier_type: 'terms', claim_id: 'c2', passed: false, score: 0.41 },
  ],
}

test('inspectJson projects the new-shape detail faithfully', () => {
  const report = inspectJson(NEW_DETAIL, TRACE)
  assert.equal(report.id, 1429)
  assert.equal(report.cost.would_have_paid_usd, 0.0042)
  assert.equal(report.cost.bill_usd, 0.0031)
  assert.equal(report.cost.savings_usd, 0.0011)
  assert.equal(report.cost.provider_cached_discount_usd, 0.00012)
  assert.equal(report.cache.kv_plan_overlap_tokens, 1900)
  assert.equal(report.cache.served_from_cache, false)
  assert.equal(report.mutations.agentic_carveout, true)
  assert.equal(report.layers.length, 2)
  assert.equal(report.layers[1].informational, true)
  assert.equal(report.verifier.receipts.length, 2)
  assert.equal(report.stage_timings_ms.provider_call_ms, 840)
})

test('inspectLines renders the verbatim stamp and the honest cache story', () => {
  const lines = inspectLines(inspectJson(NEW_DETAIL, TRACE)).join('\n')
  assert.match(lines, /would have paid\s+\$0\.0042/)
  assert.match(lines, /none - verbatim \(agentic carve-out\)/)
  assert.match(lines, /plan overlap\s+1\.9K tokens/)
  assert.match(lines, /provider discount\s+800 tokens/)
  assert.match(lines, /FAIL\s+terms/)
  assert.match(lines, /repair attempts 1/)
  assert.match(lines, /provider_call_ms/)
})

test('an old-server detail (no typed layers, no forensics) still renders', () => {
  const old = {
    id: 7,
    status: 'success',
    alias: 'byte-old',
    cost_usd: 0.002,
    cache: { layer: 'miss', kv_hit_rate: 0.2 },
  }
  const report = inspectJson(old, undefined)
  assert.equal(report.layers.length, 0)
  assert.equal(report.cache.served_from_cache, false)
  assert.equal(report.cost.bill_usd, 0.002)
  const lines = inspectLines(report).join('\n')
  assert.match(lines, /Request 7/)
  assert.match(lines, /none recorded/)
})

test('a served request reads as served, not discounted', () => {
  const served = {
    id: 9,
    status: 'success',
    alias: 'byte-served',
    provider_call_skipped: true,
    response_cache_status: 'hit',
    cache_savings_usd: 0.001,
    savings_usd: 0.001,
    raw_cost_usd: 0.001,
    byte_cost_usd: 0,
  }
  const report = inspectJson(served, undefined)
  assert.equal(report.cache.served_from_cache, true)
  const lines = inspectLines(report).join('\n')
  assert.match(lines, /served from cache\s+yes/)
  assert.match(lines, /provider discount\s+none reported/)
})
