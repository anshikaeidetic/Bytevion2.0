import assert from 'node:assert/strict'
import { test } from 'node:test'

import {
  dominanceWord,
  isEstimated,
  layerPlanParts,
  type PlanIr,
  planIdOf,
  planTotalsView,
  renderNodesTable,
  renderReconciliation,
  signatureLine,
  signedMs,
  signedUsd,
  summarizeLayerPlan,
} from './index'
import {
  PLAN_VERIFY_LINE,
  PLAN_VERIFY_REGRESSED_LINE,
  PLAN_VERIFY_UNKNOWN_LINE,
  verifyVerdict,
} from './verify'

// `bytevion plan` renders the PLAN IR the backend emits. The rendering is a set of pure
// exported functions over that IR, so they test with NO server (the command only wires the api
// client to feed them). The fixture below is shaped EXACTLY like the documented PLAN IR; a
// drift in the schema the CLI reads fails here. NEVER-WORSE: a sparse/odd field must render
// cleanly (0 / "-" / "estimated"), never NaN, and the honesty wording must not overstate.

// A two-node fixture plan IR: one calibrated node (lots of evidence) and one cold/under-floor
// node that MUST render as "estimated". --json passes this object through untouched.
function fixturePlanIr(): PlanIr {
  return {
    plan_hash: 'plan_ab12cd34',
    status: 'ready',
    cost_model_source: 'mixed',
    min_evidence_n: 5,
    projected_cost_usd: 0.012,
    projected_latency_ms: 4200,
    projected_tokens_saved: 1830,
    baseline_cost_usd: 0.02,
    baseline_latency_ms: 6000,
    dominance_status: 'dominant',
    plan_signature: {
      schema_version: 'byte.attestation.v1',
      payload: { plan_hash: 'plan_ab12cd34' },
      payload_sha256: 'abcdef0123456789aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
      signed_at: '2026-06-08T00:00:00Z',
      key_fingerprint: '3d211776c43b3ec7',
      signature: 'deadbeef'.repeat(8),
    },
    nodes: [
      {
        node_id: 'n1',
        depends_on: [],
        kind: 'plan',
        work_class_hash: 'wch_aaaa',
        selected_alias: 'byte-2-deepseek-chat',
        selected_lane: 'efficiency',
        layer_plan: { dedup: true, cache: true, route: 'strong', verifier: false },
        projected_cost_delta_usd: -0.004,
        projected_latency_delta_ms: -900,
        cache_hit_probability: 0.4,
        evidence_n: 42,
        cost_model_source: 'calibrated',
      },
      {
        node_id: 'n2',
        depends_on: ['n1'],
        kind: 'implement',
        work_class_hash: 'wch_bbbb',
        selected_alias: 'byte-1-gpt-4o',
        selected_lane: 'precision',
        layer_plan: ['dedup', 'route'],
        projected_cost_delta_usd: 0.001,
        projected_latency_delta_ms: 120,
        cache_hit_probability: 0,
        evidence_n: 2,
        cost_model_source: 'cold',
      },
    ],
  }
}

// --- signed formatting (sparse fields must never produce NaN) ---

test('signedUsd shows an explicit sign and a neutral zero', () => {
  assert.equal(signedUsd(0), '0')
  assert.equal(signedUsd(-0.004), '-$0.0040')
  assert.equal(signedUsd(0.012), '+$0.0120')
  assert.equal(signedUsd(undefined), '0')
  assert.equal(signedUsd('nope'), '0')
})

test('signedMs signs, groups thousands, and zeros cleanly', () => {
  assert.equal(signedMs(0), '0')
  assert.equal(signedMs(-900), '-900ms')
  assert.equal(signedMs(1800), '+1,800ms')
  assert.equal(signedMs(undefined), '0')
})

// --- evidence floor -> "estimated" labeling ---

test('isEstimated flags a cold source or an under-floor node, not a calibrated one', () => {
  const minN = 5
  // calibrated + above floor -> not estimated
  assert.equal(isEstimated({ evidence_n: 42, cost_model_source: 'calibrated' }, minN), false)
  // cold source is always estimated regardless of count
  assert.equal(isEstimated({ evidence_n: 999, cost_model_source: 'cold' }, minN), true)
  // mixed/calibrated but below the floor -> estimated
  assert.equal(isEstimated({ evidence_n: 2, cost_model_source: 'mixed' }, minN), true)
  // exactly at the floor -> not estimated
  assert.equal(isEstimated({ evidence_n: 5, cost_model_source: 'calibrated' }, minN), false)
})

// --- layer_plan summarization (object map, ordered list, off-layer dropping, overflow) ---

test('layerPlanParts drops off layers and keeps tagged values', () => {
  assert.deepEqual(layerPlanParts({ dedup: true, cache: false, route: 'strong', verifier: false }), [
    'dedup',
    'route:strong',
  ])
  assert.deepEqual(layerPlanParts(['dedup', 'route']), ['dedup', 'route'])
  assert.deepEqual(layerPlanParts([{ layer: 'dedup' }, { name: 'route', mode: 'fast' }]), ['dedup', 'route:fast'])
  // odd shapes fold to []
  assert.deepEqual(layerPlanParts(null), [])
  assert.deepEqual(layerPlanParts(undefined), [])
  assert.deepEqual(layerPlanParts(42), [])
})

test('summarizeLayerPlan is compact with a +N overflow and a dash for empty', () => {
  assert.equal(summarizeLayerPlan({ a: true, b: true }), 'a, b')
  assert.equal(summarizeLayerPlan({}), '-')
  assert.equal(summarizeLayerPlan(['a', 'b', 'c', 'd', 'e', 'f']), 'a, b, c, d +2')
})

// --- dominance wording is honest (never-worse strictly vs the baseline, no overclaim) ---

test('dominanceWord scopes the verdict to the baseline and never implies absolute', () => {
  assert.equal(dominanceWord('dominant'), 'dominant (never-worse vs baseline)')
  assert.equal(dominanceWord('neutral'), 'neutral (never-worse vs baseline)')
  assert.equal(dominanceWord('regressed'), 'regressed')
  // BV-029: the antonym "dominated" is NOT collapsed into the positive "dominant" verdict; it
  // (and any other non-winning token, e.g. "partial") passes through verbatim.
  assert.equal(dominanceWord('dominated'), 'dominated')
  assert.equal(dominanceWord('partial'), 'partial')
  // unknown verdicts pass through rather than being invented
  assert.equal(dominanceWord('weird'), 'weird')
  // never asserts statistical significance / p-values anywhere
  assert.ok(!/p\s*[<=]|significan|p-value/i.test(dominanceWord('dominant')))
})

// --- plan totals vs baseline ---

test('planTotalsView prices the plan against the baseline plan with a signed delta', () => {
  const t = planTotalsView(fixturePlanIr())
  assert.equal(t.planCost, '$0.0120')
  assert.equal(t.baselineCost, '$0.0200')
  // plan is cheaper than baseline -> a negative cost delta
  assert.equal(t.costDelta, '-$0.0080')
  assert.equal(t.planLatency, '4,200ms')
  assert.equal(t.baselineLatency, '6,000ms')
  assert.equal(t.latencyDelta, '-1,800ms')
  assert.equal(t.tokensSaved, '1,830')
})

// --- signature head/fingerprint line (never the full signature) ---

test('signatureLine shows the key fingerprint and a payload-hash head, not the signature', () => {
  const line = signatureLine(fixturePlanIr().plan_signature)
  assert.ok(line.includes('3d211776c43b3ec7'))
  assert.ok(line.includes('abcdef0123456789…'))
  assert.ok(line.includes('byte.attestation.v1'))
  // the raw signature is never printed
  assert.ok(!line.includes('deadbeef'))
  // an unsigned/empty envelope degrades cleanly
  assert.ok(signatureLine(undefined).includes('unsigned'))
})

test('planIdOf prefers an explicit plan_id then falls back to plan_hash', () => {
  assert.equal(planIdOf({ plan_id: 'pid_1', plan_hash: 'ph_1' }), 'pid_1')
  assert.equal(planIdOf({ plan_hash: 'ph_2' }), 'ph_2')
})

// --- the node DAG table: per-node alias/lane/layers/deltas + the estimated label ---

test('renderNodesTable shows each node and tags the under-floor/cold node "estimated"', () => {
  const out = renderNodesTable(fixturePlanIr())
  // both nodes present with their selected alias + lane
  assert.ok(out.includes('byte-2-deepseek-chat'))
  assert.ok(out.includes('efficiency'))
  assert.ok(out.includes('byte-1-gpt-4o'))
  assert.ok(out.includes('precision'))
  // the calibrated node keeps its source; the cold node reads "estimated"
  assert.ok(out.includes('calibrated'))
  assert.ok(out.includes('estimated'))
  // a compact layer plan and the signed deltas show up
  assert.ok(out.includes('route:strong'))
  assert.ok(out.includes('-$0.0040'))
  assert.ok(out.includes('-900ms'))
  // evidence counts are surfaced (so the reader sees the sample size)
  assert.ok(out.includes('42'))
})

test('renderNodesTable renders an empty plan without throwing (never-worse degrade)', () => {
  const empty: PlanIr = { ...fixturePlanIr(), nodes: [] }
  // a 1-2 node degrade or an empty DAG must still render a (header-only) table, never throw
  assert.doesNotThrow(() => renderNodesTable(empty))
})

// --- --execute reconciliation: projected vs actual, attributed by request_id ---

test('renderReconciliation pairs projected vs actual with a residual and request_id', () => {
  const ir = fixturePlanIr()
  ir.nodes[0].actual_cost_delta_usd = -0.003
  ir.nodes[0].actual_latency_delta_ms = -800
  ir.nodes[0].reconciled_by = 'request_id'
  const out = renderReconciliation(ir)
  assert.ok(out.includes('-$0.0040')) // projected cost delta
  assert.ok(out.includes('-$0.0030')) // actual cost delta
  // residual = actual - projected = (-0.003) - (-0.004) = +0.001
  assert.ok(out.includes('+$0.0010'))
  assert.ok(out.includes('request_id'))
  // a node with no actual yet shows a dash, not NaN/0 masquerading as a measurement
  assert.ok(out.includes('-'))
})

// --- plan verify wording: single observation, no per-node / statistical claim ---

test('the verify line is the exact single-observation wording and nothing more', () => {
  assert.equal(PLAN_VERIFY_LINE, 'never-worse vs direct for this task (single observation)')
  // it must NOT imply per-node validation, a DAG claim, or statistical significance
  assert.ok(!/per[- ]?node|each node|DAG/i.test(PLAN_VERIFY_LINE))
  assert.ok(!/p\s*[<=]|significan|confidence|p-value/i.test(PLAN_VERIFY_LINE))
})

// --- BV-004: the verify verdict is DRIVEN by dominance_status, never a hardcoded never-worse ---

test('verifyVerdict drives the headline from the real dominance_status (BV-004)', () => {
  // BV-004: printing a fixed "never-worse" line beside "dominance: regressed" was a self-
  // contradiction. The verdict line is now derived from the status.
  // never-worse tokens read green with the never-worse line
  assert.deepEqual(verifyVerdict('dominant'), { line: PLAN_VERIFY_LINE, tone: 'ok' })
  assert.deepEqual(verifyVerdict('neutral'), { line: PLAN_VERIFY_LINE, tone: 'ok' })
  // a regression reads as a LOSS (never "never-worse") and is loud
  assert.deepEqual(verifyVerdict('regressed'), { line: PLAN_VERIFY_REGRESSED_LINE, tone: 'bad' })
  assert.ok(/worse/i.test(PLAN_VERIFY_REGRESSED_LINE))
  assert.ok(!/never-worse/.test(PLAN_VERIFY_REGRESSED_LINE))
  // an unknown verdict is an honest neutral unknown, not a silent win
  assert.deepEqual(verifyVerdict('n/a'), { line: PLAN_VERIFY_UNKNOWN_LINE, tone: 'muted' })
  assert.deepEqual(verifyVerdict('mystery'), { line: PLAN_VERIFY_UNKNOWN_LINE, tone: 'muted' })
  // the regressed/unknown lines keep the same single-observation scoping (no over-claim)
  for (const line of [PLAN_VERIFY_REGRESSED_LINE, PLAN_VERIFY_UNKNOWN_LINE]) {
    assert.ok(/single observation/.test(line))
    assert.ok(!/per[- ]?node|each node|DAG|p\s*[<=]|significan/i.test(line))
  }
})

// --- --json passthrough: the IR object is what callers consume, untouched ---
// The command returns the raw IR under --json (run() returns `ir` before any rendering). We
// assert the contract here by confirming the fixture round-trips structurally - the rendering
// helpers above never mutate the IR they read.
test('rendering does not mutate the IR (so --json returns it untouched)', () => {
  const ir = fixturePlanIr()
  const snapshot = JSON.parse(JSON.stringify(ir))
  renderNodesTable(ir)
  planTotalsView(ir)
  signatureLine(ir.plan_signature)
  renderReconciliation(ir)
  assert.deepEqual(JSON.parse(JSON.stringify(ir)), snapshot)
})
