import assert from 'node:assert/strict'
import { test } from 'node:test'

import { type AttestationEnvelope, keyFingerprint, parseCanonicalJson, payloadHash, signPayloadHash, verifyEnvelope } from '../../lib/attest'
import RunDiff, {
  MAX_RUN_DIFF_SAMPLES,
  RUN_DIFF_NOTE,
  type RunDiffResponse,
  type RunDiffTurn,
  divergenceLabel,
  dominanceWord,
  fmtCi95,
  fmtDeltaPct,
  normalizeRunDiffPayload,
  renderTurnDiffTable,
  runDiffJsonEnvelopeText,
  runDiffHeadlineView,
  unwrapRunDiffPayload,
  signedMs,
  signedUsd,
  similarityLabel,
} from './index'

// `bytevion run-diff` renders the run-diff RESPONSE the BACKEND emits for a counterfactual replay
// of a recorded run bundle. The rendering is a set of PURE exported functions over the response, so
// they test with NO server (the command only wires the api client to feed them).
//
// HONESTY contract asserted here: the cost/latency deltas always carry their N-sample 95% CIs; the
// verbatim note ("counterfactual replay with pinned tool results; N-sample CIs, never byte-exact")
// is rendered exactly; the tool-call-sequence divergence is the quality signal (0 = identical), not
// a probability; the dominance verdict is the never-worse oracle word, never a p-value.

// A representative run-diff response: a recorded gpt-4o trajectory replayed under a cheaper,
// slightly-slower model, with the tool sequence diverging on one of three turns. Returned fresh
// from a factory so a test that tampers with it never bleeds into another.
function diffResponse(): RunDiffResponse {
  return {
    bundle_id: '7f3a2b9c1d4e5f60',
    from: { model: 'gpt-4o', total_cost_usd: 0.0240, total_latency_ms: 5400 },
    to: { model: 'byte-2-deepseek-chat', total_cost_usd: 0.0096, total_latency_ms: 6100 },
    cost_delta_pct: -60.0,
    latency_delta_pct: 13.0,
    tool_sequence_divergence: 1,
    output_similarity: 0.92,
    samples: 5,
    ci: { cost_delta_pct_ci95: [-66.4, -53.6] },
    dominance_status: 'neutral',
    note: RUN_DIFF_NOTE,
    turns: [
      { turn_index: 0, from_alias: 'gpt-4o', to_alias: 'byte-2-deepseek-chat', cost_delta_usd: -0.004, latency_delta_ms: 120, tool_calls_match: true },
      { turn_index: 1, from_alias: 'gpt-4o', to_alias: 'byte-2-deepseek-chat', cost_delta_usd: -0.006, latency_delta_ms: 300, tool_calls_match: true },
      { turn_index: 2, from_alias: 'gpt-4o', to_alias: 'byte-2-deepseek-chat', cost_delta_usd: -0.0044, latency_delta_ms: 280, tool_calls_match: false },
    ],
  }
}

// --- delta-percent formatting: explicit sign (negative = cheaper/faster), neutral zero, never NaN ---

test('fmtDeltaPct signs a delta (negative = cheaper/faster) and zeros cleanly', () => {
  assert.equal(fmtDeltaPct(0), '0%')
  // a cost that went DOWN under the counterfactual model reads as a negative delta
  assert.equal(fmtDeltaPct(-60.0), '-60.0%')
  // a latency that went UP reads as a positive delta (honest: the alternative was slower)
  assert.equal(fmtDeltaPct(13.0), '+13.0%')
  assert.equal(fmtDeltaPct(undefined), '0%')
  assert.equal(fmtDeltaPct('nope'), '0%')
})

// --- signed money / ms deltas for the per-turn rows ---

test('signedUsd and signedMs sign per-turn deltas with a neutral zero', () => {
  assert.equal(signedUsd(-0.004), '-$0.0040')
  assert.equal(signedUsd(0.012), '+$0.0120')
  assert.equal(signedUsd(0), '0')
  assert.equal(signedMs(280), '+280ms')
  assert.equal(signedMs(-50), '-50ms')
  assert.equal(signedMs(0), '0ms')
})

// --- CI rendering: always a bracketed pair; a malformed CI is visibly incomplete ---

test('fmtCi95 renders a [lo, hi] percent pair and degrades a bad CI to dashes', () => {
  assert.equal(fmtCi95([-66.4, -53.6]), '[-66.4%, -53.6%]')
  assert.equal(fmtCi95(undefined), '[-, -]')
  assert.equal(fmtCi95([1]), '[-, -]')
  assert.equal(fmtCi95(['x', 'y']), '[-, -]')
})

// --- the trajectory quality signals: divergence (0 = identical) + output similarity (0..1) ---

test('divergenceLabel reads 0 as identical and a positive count as diverged turns (no probability)', () => {
  assert.equal(divergenceLabel(0), 'identical (same tools, same order)')
  assert.equal(divergenceLabel(1), '1 turn(s) diverged')
  assert.equal(divergenceLabel(3), '3 turn(s) diverged')
  // never asserts a probability / p-value of correctness
  assert.ok(!/p\s*[<=]|probab|p-value/i.test(divergenceLabel(1)))
})

test('similarityLabel scales a 0..1 similarity to a percent and dashes a missing value', () => {
  assert.equal(similarityLabel(0.92), '92.0%')
  assert.equal(similarityLabel(1), '100.0%')
  // an already-percent value passes through
  assert.equal(similarityLabel(85), '85.0%')
  assert.equal(similarityLabel(undefined), '-')
  assert.equal(similarityLabel('x'), '-')
})

// --- dominance wording is honest (never-worse vs the recorded baseline, no p-value) ---

test('dominanceWord maps ONLY the winning token to never-worse (BV-029)', () => {
  // ONLY the backend's winning token "dominant" is the never-worse win.
  assert.equal(dominanceWord('dominant'), 'never-worse')
  assert.equal(dominanceWord('neutral'), 'neutral')
  assert.equal(dominanceWord('regressed'), 'regressed')
  // BV-029: the antonym "dominated" (and any other/unknown token) passes through verbatim, never
  // collapsed into the positive verdict.
  assert.equal(dominanceWord('dominated'), 'dominated')
  assert.equal(dominanceWord('partial'), 'partial')
  assert.equal(dominanceWord('weird'), 'weird')
  assert.ok(!/p\s*[<=]|significan|p-value/i.test(dominanceWord('dominant')))
})

// --- the headline view: from/to totals, the deltas WITH the cost CI + samples, the signals ---

test('runDiffHeadlineView surfaces the from/to totals, deltas WITH the cost CI, and the signals', () => {
  const v = runDiffHeadlineView(diffResponse())
  assert.equal(v.bundleId, '7f3a2b9c1d4e5f60')
  assert.equal(v.fromModel, 'gpt-4o')
  assert.equal(v.toModel, 'byte-2-deepseek-chat')
  assert.equal(v.fromCost, '$0.0240')
  assert.equal(v.toCost, '$0.0096')
  assert.equal(v.fromLatency, '5,400ms')
  assert.equal(v.toLatency, '6,100ms')
  assert.equal(v.costDelta, '-60.0%')
  assert.equal(v.costDeltaCi, '[-66.4%, -53.6%]')
  assert.equal(v.latencyDelta, '+13.0%')
  assert.equal(v.samples, 5)
  assert.equal(v.divergence, '1 turn(s) diverged')
  assert.equal(v.similarity, '92.0%')
  assert.equal(v.dominance, 'neutral')
  // the verbatim honesty note is carried through exactly
  assert.equal(v.note, RUN_DIFF_NOTE)
})

test('runDiffHeadlineView falls back to the canonical note + >=1 samples on a sparse response', () => {
  const v = runDiffHeadlineView({ bundle_id: 'x', from: {}, to: {} })
  // a missing note still renders the contract string (it is never blank / fabricated)
  assert.equal(v.note, RUN_DIFF_NOTE)
  // samples never reads below 1 (a single replay is one sample, never zero)
  assert.equal(v.samples, 1)
  // sparse sides degrade cleanly, never to NaN
  assert.equal(v.fromCost, '$0.0000')
  assert.equal(v.costDeltaCi, '[-, -]')
})

// --- the verbatim honesty note contract (pinned so backend wording drift fails the build) ---

// --- BV-031: --samples is capped so a counterfactual replay can't run away spending tokens ---

test('--samples flag declares a min of 1 and a max of MAX_RUN_DIFF_SAMPLES (BV-031)', () => {
  const samples: any = (RunDiff as any).flags?.samples
  assert.ok(samples, 'the samples flag exists')
  assert.equal(samples.min, 1)
  // The cap is what stops an unbounded, token-spending replay (each sample re-runs the whole trajectory).
  assert.equal(samples.max, MAX_RUN_DIFF_SAMPLES)
})

test('MAX_RUN_DIFF_SAMPLES is a sane positive bound', () => {
  assert.ok(Number.isInteger(MAX_RUN_DIFF_SAMPLES))
  assert.equal(MAX_RUN_DIFF_SAMPLES, 10)
})

test('RUN_DIFF_NOTE is the exact honesty string and names the three guardrails', () => {
  assert.equal(RUN_DIFF_NOTE, 'counterfactual replay with pinned tool results; N-sample CIs, never byte-exact')
  assert.ok(/pinned tool results/i.test(RUN_DIFF_NOTE))
  assert.ok(/N-sample CIs/i.test(RUN_DIFF_NOTE))
  assert.ok(/never byte-exact/i.test(RUN_DIFF_NOTE))
})

// --- the per-turn diff table: model each side, signed deltas, tool-sequence match per turn ---

test('renderTurnDiffTable shows each turn with the models, signed deltas, and the per-turn match', () => {
  const out = renderTurnDiffTable(diffResponse().turns as RunDiffTurn[])
  // every turn index present
  assert.ok(out.includes('0'))
  assert.ok(out.includes('1'))
  assert.ok(out.includes('2'))
  // both models rendered
  assert.ok(out.includes('gpt-4o'))
  assert.ok(out.includes('byte-2-deepseek-chat'))
  // signed per-turn cost delta (cheaper on a turn reads negative)
  assert.ok(out.includes('-$0.0060'))
  // signed per-turn latency delta
  assert.ok(out.includes('+300ms'))
  // the tool-sequence match per turn is shown as same / diverged (the quality signal)
  assert.ok(out.includes('same'))
  assert.ok(out.includes('diverged'))
  // never a probability / p-value
  assert.ok(!/p\s*[<=]\s*0?\.\d|p-value/i.test(out))
})

test('renderTurnDiffTable renders an empty turn list without throwing', () => {
  assert.doesNotThrow(() => renderTurnDiffTable([]))
})

// --- the full report (headline + per-turn + note) contains the cost/latency/tool-sequence/CIs ---

test('the rendered fields together cover cost, latency, tool-sequence, CIs, and the note', () => {
  const res = diffResponse()
  const v = runDiffHeadlineView(res)
  const turnTable = renderTurnDiffTable(res.turns as RunDiffTurn[])
  // cost delta + its CI
  assert.ok(v.costDelta.includes('60.0%'))
  assert.ok(v.costDeltaCi.includes('-66.4%') && v.costDeltaCi.includes('-53.6%'))
  // latency delta
  assert.ok(v.latencyDelta.includes('13.0%'))
  // tool-call-sequence divergence
  assert.ok(/diverged/.test(v.divergence))
  // the per-turn slice of the trajectory
  assert.ok(/diverged|same/.test(turnTable))
  // the honesty note, verbatim
  assert.equal(v.note, RUN_DIFF_NOTE)
})

test('unwrapRunDiffPayload unwraps the signed envelope payload for rendering', () => {
  const payload = diffResponse()
  const envelope: AttestationEnvelope = {
    schema_version: 'byte.run_diff.v1',
    payload,
    payload_sha256: 'a'.repeat(64),
    signed_at: '2026-06-08T00:00:00Z',
    key_fingerprint: 'keyfp',
    signature: 'b'.repeat(64),
  }
  const unwrapped = unwrapRunDiffPayload(envelope) as any
  assert.equal(unwrapped.bundle_id, payload.bundle_id)
  assert.equal(unwrapped.payload_sha256, undefined)
  assert.equal(unwrapped.signature, undefined)
})

test('runDiffJsonEnvelopeText preserves raw signed JSON so redirected --json remains verifiable', () => {
  const key = 'org-key-run-diff-001'
  const payloadText = `{
    "bundle_id": "b-micro",
    "from": { "model": "gpt-4o", "total_cost_usd": 9e-05, "total_latency_ms": 1000 },
    "to": { "model": "byte-cheap", "total_cost_usd": 0.0, "total_latency_ms": 900 },
    "cost_delta_pct": -100.0,
    "latency_delta_pct": -10.0,
    "tool_sequence_divergence": 0,
    "output_similarity": 1.0,
    "samples": 1,
    "ci": { "cost_delta_pct_ci95": [-100.0, -100.0] },
    "dominance_status": "dominant",
    "note": "${RUN_DIFF_NOTE}"
  }`
  const payload = parseCanonicalJson(payloadText)
  const payloadSha = payloadHash(payload)
  const envelopeText = `{
    "schema_version": "byte.run_diff.v1",
    "payload": ${payloadText},
    "payload_sha256": "${payloadSha}",
    "signed_at": "2026-06-08T00:00:00Z",
    "key_fingerprint": "${keyFingerprint(key)}",
    "signature": "${signPayloadHash(payloadSha, key)}"
  }`
  const parsed = JSON.parse(envelopeText)
  const emitted = runDiffJsonEnvelopeText(parsed, envelopeText)
  const verified = verifyEnvelope(parseCanonicalJson(emitted) as AttestationEnvelope, key)
  assert.equal(verified.ok, true)
  assert.equal(verified.reason, '')

  const broken = verifyEnvelope(parseCanonicalJson(JSON.stringify(parsed)) as AttestationEnvelope, key)
  assert.equal(broken.ok, false)
  assert.equal(broken.reason, 'payload_hash_mismatch')
})

test('normalizeRunDiffPayload carries --to-preset into the display payload when an older backend omits it', () => {
  const payload = diffResponse()
  payload.to = { ...payload.to, model: payload.from.model }
  const normalized = normalizeRunDiffPayload(
    {
      schema_version: 'byte.run_diff.v1',
      payload,
      payload_sha256: 'a'.repeat(64),
      signed_at: '2026-06-08T00:00:00Z',
      key_fingerprint: 'keyfp',
      signature: 'b'.repeat(64),
    },
    { toPreset: 'balanced' },
  )
  assert.equal(normalized.to_preset, 'balanced')
  assert.equal(normalized.to.preset, 'balanced')
  assert.match(runDiffHeadlineView(normalized).toModel, /preset balanced/)
})
