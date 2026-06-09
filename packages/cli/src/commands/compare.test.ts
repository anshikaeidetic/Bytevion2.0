import assert from 'node:assert/strict'
import { test } from 'node:test'

import { aggregate, jsonEnvelope, runCompareOnce, tCritical95, tInterval, toSample, type SampleMetrics } from './compare'
import { diffAgainstBaseline, metricsFromRun, parseSuite, type BaselineMetrics } from '../lib/compare-suite'

// These exercise the PURE statistics + SSE-folding logic that the multi-sample compare path
// is built on. The api client is mocked as a plain async generator (no network, no server).
// Single-sample behaviour is covered structurally by runCompareOnce; the math here is what
// the --samples aggregation reports.

// --- t critical values -----------------------------------------------------------------

test('tCritical95 returns exact small-sample values and converges toward 1.96', () => {
  assert.equal(tCritical95(1), 12.706)
  assert.equal(tCritical95(2), 4.303)
  assert.equal(tCritical95(9), 2.262)
  assert.equal(tCritical95(0), 0)
})

test('tCritical95 INTERPOLATES an off-table df instead of rounding df up (BV-010)', () => {
  // BV-010: rounding df UP to the next row yields a SMALLER t and an over-narrow CI. We now
  // interpolate between the bracketing rows, which is strictly LARGER (more conservative) than the
  // old df=12 row value for df=11.
  // df=11 lies between df=10 (2.228) and df=12 (2.179): 2.228 + 0.5*(2.179-2.228) = 2.2035.
  assert.ok(Math.abs(tCritical95(11) - 2.2035) < 1e-9)
  // it must be wider than the old (buggy) behaviour of snapping to the df=12 row.
  assert.ok(tCritical95(11) > 2.179)
  // df=200 (above the df=120 row) interpolates toward the normal: 1.96 + (1.98-1.96)*(120/200)=1.972
  // which is exactly the value the QA report cites as correct (was 1.960).
  assert.ok(Math.abs(tCritical95(200) - 1.972) < 1e-9)
  // a very large df approaches 1.96 from above but never undershoots it.
  assert.ok(tCritical95(100000) > 1.96)
  assert.ok(tCritical95(100000) < 1.9601)
})

// --- t-interval ------------------------------------------------------------------------

test('tInterval of a single sample has zero CI half-width (single-sample path unchanged)', () => {
  const i = tInterval([0.42])
  assert.equal(i.n, 1)
  assert.equal(i.mean, 0.42)
  assert.equal(i.ci, 0)
})

test('tInterval computes mean and a positive CI half-width for n>1', () => {
  const i = tInterval([2, 4, 6])
  assert.equal(i.n, 3)
  assert.equal(i.mean, 4)
  // sd=2, se=2/sqrt(3); ci = t(df=2)=4.303 * se
  const se = 2 / Math.sqrt(3)
  assert.ok(Math.abs(i.ci - 4.303 * se) < 1e-9)
  assert.ok(i.ci > 0)
})

test('tInterval of an empty sample is all zeros', () => {
  assert.deepEqual(tInterval([]), { mean: 0, ci: 0, n: 0 })
})

test('tInterval of identical values has zero CI (no variance)', () => {
  const i = tInterval([5, 5, 5, 5])
  assert.equal(i.mean, 5)
  assert.equal(i.ci, 0)
  // a valid interval carries no degraded marker.
  assert.equal(i.valid, undefined)
})

test('tInterval flags a non-finite sample with an explicit marker, never a silent null (BV-070)', () => {
  // BV-070: a NaN/Infinity in the sample used to produce a NaN mean/ci that serialized to `null`
  // in --json (mis-read as 0). It is now rejected up front with an explicit { valid: false }.
  const nan = tInterval([Number.NaN, 1])
  assert.equal(nan.valid, false)
  assert.equal(nan.mean, 0)
  assert.equal(nan.ci, 0)
  assert.equal(nan.n, 2)
  const inf = tInterval([1, Number.POSITIVE_INFINITY, 2])
  assert.equal(inf.valid, false)
  // mean/ci are forced to finite 0 so a consumer never sees NaN/null masquerading as a number.
  assert.ok(Number.isFinite(inf.mean) && Number.isFinite(inf.ci))
})

test('tInterval guards a variance overflow on extreme inputs (BV-070)', () => {
  // [1e300, -1e300]: the squared deviations overflow to +Infinity, so the CI would be NaN. The
  // Number.isFinite guard catches it and marks the interval degraded rather than emitting null.
  const i = tInterval([1e300, -1e300])
  assert.equal(i.valid, false)
  assert.ok(Number.isFinite(i.ci))
})

// --- toSample --------------------------------------------------------------------------

test('toSample coerces missing/garbage fields without throwing', () => {
  const s = toSample({ cost_usd: '0.01', latency_ms: 120, accuracy_lift: 0.03, dominance_status: 'dominant' })
  assert.equal(s.cost_usd, 0.01)
  assert.equal(s.latency_ms, 120)
  assert.equal(s.accuracy_lift, 0.03)
  assert.equal(s.dominance_status, 'dominant')
  // Absent numerics default to 0, absent dominance to 'n/a'.
  const empty = toSample(undefined)
  assert.equal(empty.cost_usd, 0)
  assert.equal(empty.tokens_in, 0)
  assert.equal(empty.dominance_status, 'n/a')
})

// --- aggregate -------------------------------------------------------------------------

function pair(byte: Partial<SampleMetrics>, direct: Partial<SampleMetrics> = {}): { direct: SampleMetrics; byte: SampleMetrics } {
  return { direct: toSample(direct), byte: toSample(byte) }
}

test('aggregate computes per-lane means, win-rate, and dominance distribution', () => {
  const samples = [
    pair({ cost_usd: 0.01, latency_ms: 100, savings_usd: 0.02, savings_pct: 50, latency_saved_ms: 40, accuracy_lift: 0.02, dominance_status: 'dominant' }, { cost_usd: 0.03, latency_ms: 140 }),
    pair({ cost_usd: 0.02, latency_ms: 120, savings_usd: 0.01, savings_pct: 25, latency_saved_ms: -10, accuracy_lift: 0.0, dominance_status: 'neutral' }, { cost_usd: 0.03, latency_ms: 110 }),
    pair({ cost_usd: 0.05, latency_ms: 200, savings_usd: -0.01, savings_pct: -10, latency_saved_ms: -50, accuracy_lift: -0.04, dominance_status: 'regressed' }, { cost_usd: 0.04, latency_ms: 150 }),
  ]
  const agg = aggregate(samples)
  assert.equal(agg.n, 3)
  // Byte cost mean = (0.01+0.02+0.05)/3
  assert.ok(Math.abs(agg.byte.cost.mean - 0.08 / 3) < 1e-9)
  // Direct cost mean = (0.03+0.03+0.04)/3
  assert.ok(Math.abs(agg.direct.cost.mean - 0.1 / 3) < 1e-9)
  // Wins: sample1 cheaper+faster (win), sample2 cheaper (win), sample3 regressed (no win) → 2/3
  assert.ok(Math.abs(agg.winRate - 2 / 3) < 1e-9)
  assert.deepEqual(agg.dominance, { dominant: 1, neutral: 1, regressed: 1 })
  // Accuracy lift mean = (0.02 + 0 - 0.04)/3
  assert.ok(Math.abs(agg.accuracyLift.mean - -0.02 / 3) < 1e-9)
})

test('aggregate counts a regressed-but-cheaper sample as NOT a win', () => {
  const agg = aggregate([
    pair({ savings_usd: 0.05, savings_pct: 60, latency_saved_ms: 100, dominance_status: 'regressed' }),
  ])
  assert.equal(agg.winRate, 0)
  assert.deepEqual(agg.dominance, { regressed: 1 })
})

test('aggregate of zero samples is safe', () => {
  const agg = aggregate([])
  assert.equal(agg.n, 0)
  assert.equal(agg.winRate, 0)
  assert.deepEqual(agg.dominance, {})
})

// --- runCompareOnce (mocked SSE generator) ---------------------------------------------

function mockApi(events: any[]): { compareStream(body: Record<string, unknown>): AsyncGenerator<any> } {
  return {
    async *compareStream() {
      for (const e of events) yield e
    },
  }
}

test('runCompareOnce folds the direct and byte panels and lifts compare_summary', async () => {
  const api = mockApi([
    { panel: 'direct', metrics: { cost_usd: 0.03, latency_ms: 140, tokens_in: 10, tokens_out: 20 } },
    { panel: 'byte', metrics: { cost_usd: 0.01, latency_ms: 100, savings_usd: 0.02, dominance_status: 'dominant', compare_summary: { savings_usd: 0.02, latency_saved_ms: 40 } } },
    { panel: 'noise', metrics: { cost_usd: 999 } }, // ignored: not a known lane
  ])
  const { direct, byte, summary } = await runCompareOnce(api, { messages: [], model: 'auto' })
  assert.equal(direct.cost_usd, 0.03)
  assert.equal(byte.cost_usd, 0.01)
  assert.equal(byte.dominance_status, 'dominant')
  assert.equal(summary.savings_usd, 0.02)
  assert.equal(summary.latency_saved_ms, 40)
})

test('runCompareOnce tolerates a stream with no usable panels', async () => {
  const api = mockApi([{ panel: 'keepalive' }, { foo: 'bar' }])
  const { direct, byte, summary } = await runCompareOnce(api, {})
  assert.deepEqual(direct, {})
  assert.deepEqual(byte, {})
  assert.deepEqual(summary, {})
})

test('runCompareOnce N times via the same mock yields independent samples', async () => {
  // Simulates the --samples loop: each call drains a fresh generator.
  const make = (cost: number) =>
    mockApi([
      { panel: 'direct', metrics: { cost_usd: 0.03 } },
      { panel: 'byte', metrics: { cost_usd: cost, dominance_status: 'dominant', compare_summary: {} } },
    ])
  const costs = [0.01, 0.02, 0.015]
  const samples: Array<{ direct: SampleMetrics; byte: SampleMetrics }> = []
  for (const c of costs) {
    const { direct, byte } = await runCompareOnce(make(c), {})
    samples.push({ direct: toSample(direct), byte: toSample(byte) })
  }
  const agg = aggregate(samples)
  assert.equal(agg.n, 3)
  assert.ok(Math.abs(agg.byte.cost.mean - 0.045 / 3) < 1e-9)
})

// --- suite: prompt parsing + baseline diff (pure logic for --suite gating) -------------

test('parseSuite reads plain text one prompt per line, skipping blanks and comments', () => {
  const prompts = parseSuite('# a header\nfirst prompt\n\n  second prompt  \n# trailing comment', 'set.txt')
  assert.equal(prompts.length, 2)
  assert.equal(prompts[0].prompt, 'first prompt')
  assert.equal(prompts[1].prompt, 'second prompt')
  // Line number is the stable id.
  assert.equal(prompts[0].id, '2')
})

test('parseSuite reads a JSON array of strings', () => {
  const prompts = parseSuite('["alpha","beta"]', 'set.json')
  assert.deepEqual(prompts.map((p) => p.prompt), ['alpha', 'beta'])
  assert.deepEqual(prompts.map((p) => p.id), ['1', '2'])
})

test('parseSuite reads a JSON array of {id, prompt} objects and honors ids', () => {
  const prompts = parseSuite('[{"id":"summarize","prompt":"do x"},{"prompt":"do y"}]', 'set.json')
  assert.equal(prompts[0].id, 'summarize')
  assert.equal(prompts[0].prompt, 'do x')
  assert.equal(prompts[1].id, '2')
})

test('parseSuite throws a clear error on malformed JSON', () => {
  assert.throws(() => parseSuite('[oops', 'broken.json'), /not valid JSON/)
})

test('metricsFromRun lifts dominance/accuracy/savings from byte panel and summary', () => {
  const m = metricsFromRun({
    byte: { dominance_status: 'dominant', accuracy_lift: 0.03, savings_pct: 40 },
    summary: { savings_usd: 0.02, latency_saved_ms: 50 },
  })
  assert.equal(m.dominance, 'dominant')
  assert.equal(m.accuracy_lift, 0.03)
  assert.equal(m.savings_usd, 0.02)
  assert.equal(m.savings_pct, 40)
  assert.equal(m.latency_saved_ms, 50)
})

const base: BaselineMetrics = { dominance: 'dominant', accuracy_lift: 0.05, savings_usd: 0.02, savings_pct: 50, latency_saved_ms: 40 }

test('diffAgainstBaseline flags a dominance regression', () => {
  const d = diffAgainstBaseline({ ...base, dominance: 'neutral' }, base)
  assert.equal(d.regressed, true)
  assert.match(d.reasons.join(' '), /dominance dominant → neutral/)
})

test('diffAgainstBaseline flags an accuracy-lift drop beyond the epsilon', () => {
  const d = diffAgainstBaseline({ ...base, accuracy_lift: 0.01 }, base)
  assert.equal(d.regressed, true)
  assert.match(d.reasons.join(' '), /accuracy lift/)
})

test('diffAgainstBaseline does NOT flag noise within the accuracy epsilon', () => {
  const d = diffAgainstBaseline({ ...base, accuracy_lift: 0.047 }, base) // 0.003 below, < 0.005 epsilon
  assert.equal(d.regressed, false)
  assert.deepEqual(d.reasons, [])
})

test('diffAgainstBaseline does NOT flag an improvement', () => {
  const d = diffAgainstBaseline({ ...base, accuracy_lift: 0.09 }, base)
  assert.equal(d.regressed, false)
})

test('diffAgainstBaseline treats a missing baseline as no regression (first run)', () => {
  const d = diffAgainstBaseline(base, undefined)
  assert.equal(d.regressed, false)
})

test('diffAgainstBaseline does not flag a dominance improvement (regressed → dominant)', () => {
  const d = diffAgainstBaseline(base, { ...base, dominance: 'regressed' })
  assert.equal(d.regressed, false)
})

// --- BV-030: not_measured / n/a rank BELOW neutral, so losing the measurement is a regression ---

test('diffAgainstBaseline flags a measured-neutral baseline degrading to not_measured (BV-030)', () => {
  // A baseline that measured "neutral" degrading to a current "not_measured" is a silent loss of
  // the quality signal; it must flag (not_measured ranks below neutral now).
  const neutralBase: BaselineMetrics = { ...base, dominance: 'neutral' }
  const d = diffAgainstBaseline({ ...neutralBase, dominance: 'not_measured' }, neutralBase)
  assert.equal(d.regressed, true)
  assert.match(d.reasons.join(' '), /dominance neutral → not_measured/)
})

test('diffAgainstBaseline flags neutral → n/a, and treats an unknown token as unmeasured (BV-030)', () => {
  const neutralBase: BaselineMetrics = { ...base, dominance: 'neutral' }
  assert.equal(diffAgainstBaseline({ ...neutralBase, dominance: 'n/a' }, neutralBase).regressed, true)
  // an unknown/future token folds to the unmeasured rank, so it can only flag, never mask.
  assert.equal(diffAgainstBaseline({ ...neutralBase, dominance: 'mystery' }, neutralBase).regressed, true)
})

test('diffAgainstBaseline does NOT flag an unmeasured baseline that stays unmeasured (BV-030)', () => {
  // not_measured -> not_measured is no change (same rank), so it must not flag.
  const naBase: BaselineMetrics = { ...base, dominance: 'not_measured' }
  assert.equal(diffAgainstBaseline({ ...naBase, dominance: 'n/a' }, naBase).regressed, false)
  // an unmeasured current improving to neutral/dominant is never a regression.
  assert.equal(diffAgainstBaseline({ ...naBase, dominance: 'neutral' }, naBase).regressed, false)
  assert.equal(diffAgainstBaseline({ ...naBase, dominance: 'dominant' }, naBase).regressed, false)
})

test('not_measured still ranks ABOVE a real regression (BV-030)', () => {
  // failing to measure is not the same as measuring a loss: a dominant baseline -> not_measured
  // flags (lost the signal), but not_measured -> regressed also flags (a real loss is worse).
  const domBase: BaselineMetrics = { ...base, dominance: 'dominant' }
  assert.equal(diffAgainstBaseline({ ...domBase, dominance: 'not_measured' }, domBase).regressed, true)
  const naBase: BaselineMetrics = { ...base, dominance: 'not_measured' }
  assert.equal(diffAgainstBaseline({ ...naBase, dominance: 'regressed' }, naBase).regressed, true)
})

// --- BV-066: stable { mode, result } discriminator for compare --json ---

test('jsonEnvelope tags every compare --json shape with a stable discriminator (BV-066)', () => {
  // BV-066: the three --json shapes (single / samples / suite) used to differ with no marker; a
  // consumer now reads one envelope shape and switches on `mode`.
  const single = jsonEnvelope('single', { direct: {}, byte: {}, summary: {} })
  assert.equal(single.mode, 'single')
  assert.deepEqual(single.result, { direct: {}, byte: {}, summary: {} })
  const samples = jsonEnvelope('samples', { samples: 5, aggregate: {} })
  assert.equal(samples.mode, 'samples')
  const suite = jsonEnvelope('suite', { total: 3, regressed: 0 })
  assert.equal(suite.mode, 'suite')
  // the result is carried through untouched (no shape coercion).
  assert.deepEqual(suite.result, { total: 3, regressed: 0 })
})
