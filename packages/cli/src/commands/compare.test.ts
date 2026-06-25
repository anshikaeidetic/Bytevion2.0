import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'

import { aggregate, attachmentsLine, foldSamples, jsonEnvelope, resolveAttachmentIds, runCompareOnce, tCritical95, tInterval, tokensOf, toSample, verdictLine, withAttachmentIds, type SampleMetrics } from './compare'
import { diffAgainstBaseline, metricsFromRun, parseSuite, runSuite, type BaselineMetrics, type SuiteRunner } from '../lib/compare-suite'
import { ByteError } from '../lib/errors'

// Strip ANSI color codes so verdict assertions read the words, not the theme escapes.
const strip = (s: string): string => s.replace(/\u001B\[[0-9;]*m/g, '')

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

test('runCompareOnce ignores empty error_code fields on valid lane metrics', async () => {
  const api = mockApi([
    { panel: 'direct', metrics: { status: 'success', error_code: '', cost_usd: 0.03 } },
    { panel: 'byte', metrics: { status: 'success', error_code: '', cost_usd: 0.01, compare_summary: { savings_usd: 0.02 } } },
  ])
  const { direct, byte, summary, errors } = await runCompareOnce(api, {})
  assert.equal(direct.cost_usd, 0.03)
  assert.equal(byte.cost_usd, 0.01)
  assert.equal(summary.savings_usd, 0.02)
  assert.deepEqual(errors, {})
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

// ==========================================================================================
// C5: the verdict line speaks the FULL dominance vocabulary. The old renderer knew only
// dominant/regressed; partial/failed/baseline/not_measured all fell into the cheaper/faster
// heuristic and (with zero savings) rendered a calm "Neutral — no clear difference".
// ==========================================================================================

test('verdictLine renders a PARTIAL pair as a one-axis win, never "Neutral" (C5)', () => {
  const line = strip(verdictLine('partial', 'quality_held', 0, 0, 0))
  assert.match(line, /Byte wins on one axis/)
  assert.ok(!line.includes('Neutral'), `partial must not read as Neutral: ${line}`)
})

test('verdictLine renders a FAILED pair as a loud comparison failure, NEVER "Neutral" (C5)', () => {
  const line = strip(verdictLine('failed', 'not_measured', 0, 0, 0))
  assert.match(line, /Comparison failed — a lane errored/)
  assert.ok(!line.includes('Neutral'), `failed must never read as Neutral: ${line}`)
  // Even with positive panel savings, a failed pair claims NO win: nothing was compared.
  const withSavings = strip(verdictLine('failed', 'quality_held', 0.02, 50, 100))
  assert.match(withSavings, /Comparison failed/)
  assert.ok(!withSavings.includes('cheaper'))
})

test('verdictLine renders baseline / not_measured as muted reference states, not Neutral (C5)', () => {
  assert.match(strip(verdictLine('baseline', 'not_measured', 0, 0, 0)), /Baseline — reference measurement only/)
  assert.match(strip(verdictLine('not_measured', 'not_measured', 0, 0, 0)), /Not measured — no quality verdict/)
})

test('verdictLine suffixes EVERY verdict with the divergence flag from compare_summary (B12)', () => {
  for (const d of ['dominant', 'partial', 'failed', 'regressed', 'baseline', 'not_measured', 'neutral-ish']) {
    const line = strip(verdictLine(d, 'quality_held', 0.01, 10, 5, true))
    assert.match(line, /content divergence risk/, `divergence suffix missing on "${d}": ${line}`)
  }
  // and never appears when the summary does not flag it.
  assert.ok(!strip(verdictLine('dominant', 'quality_held', 0.01, 10, 5, false)).includes('divergence'))
})

test('verdictLine "cheaper" gates on real dollars, not a rounding-artifact pct (C12)', () => {
  // savings_usd == 0 with a positive savings_pct must NOT claim a win.
  const line = strip(verdictLine('something_else', 'quality_held', 0, 12, 0))
  assert.ok(!line.includes('cheaper'), `zero-dollar pct must not claim cheaper: ${line}`)
  assert.match(line, /Neutral/)
  // savings_usd > 0 claims the win exactly as before, with the pct as display.
  assert.match(strip(verdictLine('something_else', 'quality_held', 0.004, 12, 0)), /12% cheaper/)
  // a real-but-sub-half-percent win says "cheaper" without a misleading "0% cheaper".
  const tiny = strip(verdictLine('something_else', 'quality_held', 0.0001, 0.2, 0))
  assert.match(tiny, /Byte wins — cheaper/)
  assert.ok(!tiny.includes('0% cheaper'))
})

// ==========================================================================================
// C6: compare-suite dominance ranking covers the full vocabulary, with partial BETWEEN the
// full wins and neutral, and failed at the bottom alongside regressed.
// ==========================================================================================

test('suite rank: baseline partial → current neutral FLAGS a regression (C6)', () => {
  // Old table: partial was unknown → unmeasured rank 1, BELOW neutral 2, so this exact drop
  // (a one-axis win degrading to no difference) silently passed as an "improvement".
  const partialBase: BaselineMetrics = { ...base, dominance: 'partial' }
  const d = diffAgainstBaseline({ ...partialBase, dominance: 'neutral' }, partialBase)
  assert.equal(d.regressed, true)
  assert.match(d.reasons.join(' '), /dominance partial → neutral/)
})

test('suite rank: baseline neutral → current partial is an IMPROVEMENT, never a flag (C6)', () => {
  // Old table false-flagged this (neutral 2 → unknown-partial 1 read as a drop).
  const neutralBase: BaselineMetrics = { ...base, dominance: 'neutral' }
  assert.equal(diffAgainstBaseline({ ...neutralBase, dominance: 'partial' }, neutralBase).regressed, false)
})

test('suite rank: full ordering dominant/improved > partial > neutral > unmeasured > failed/regressed (C6)', () => {
  // dominant → partial drops: a clean sweep degrading to a one-axis win flags.
  assert.equal(diffAgainstBaseline({ ...base, dominance: 'partial' }, base).regressed, true)
  // partial → dominant improves.
  const partialBase: BaselineMetrics = { ...base, dominance: 'partial' }
  assert.equal(diffAgainstBaseline({ ...partialBase, dominance: 'dominant' }, partialBase).regressed, false)
  // neutral → failed is a regression: an errored pair is never a held bar.
  const neutralBase: BaselineMetrics = { ...base, dominance: 'neutral' }
  assert.equal(diffAgainstBaseline({ ...neutralBase, dominance: 'failed' }, neutralBase).regressed, true)
  // not_measured → failed still flags: failed ranks BELOW the unmeasured states (the old
  // table folded failed to the same unmeasured rank, so this drop passed silently).
  const naBase: BaselineMetrics = { ...base, dominance: 'not_measured' }
  assert.equal(diffAgainstBaseline({ ...naBase, dominance: 'failed' }, naBase).regressed, true)
  // failed → failed holds (no drop), and failed → anything measured is an improvement.
  const failedBase: BaselineMetrics = { ...base, dominance: 'failed' }
  assert.equal(diffAgainstBaseline({ ...failedBase, dominance: 'failed' }, failedBase).regressed, false)
  assert.equal(diffAgainstBaseline({ ...failedBase, dominance: 'neutral' }, failedBase).regressed, false)
  // baseline ranks with the unmeasured states: neutral → baseline flags (lost the signal).
  assert.equal(diffAgainstBaseline({ ...neutralBase, dominance: 'baseline' }, neutralBase).regressed, true)
})

// ==========================================================================================
// C7: lane errors surface. runCompareOnce folds status:"error" / error_code / SSE error
// events into per-lane errors; foldSamples EXCLUDES errored runs from every interval.
// ==========================================================================================

test('runCompareOnce surfaces a per-panel status:"error" + error_code as a lane error (C7)', async () => {
  const api = mockApi([
    { panel: 'direct', metrics: { cost_usd: 0.03 } },
    { panel: 'byte', metrics: { status: 'error', error_code: 'BYTE_UPSTREAM_TIMEOUT' } },
  ])
  const run = await runCompareOnce(api, {})
  assert.equal(run.errors.byte?.code, 'BYTE_UPSTREAM_TIMEOUT')
  assert.equal(run.errors.direct, undefined)
  // the healthy lane's panel still folds normally.
  assert.equal(run.direct.cost_usd, 0.03)
})

test('runCompareOnce surfaces a dedicated SSE error event with a panel name (C7)', async () => {
  const api = mockApi([
    { type: 'error', panel: 'direct', error: { code: 'BYTE_PROVIDER_DOWN', message: 'upstream 503' } },
    { panel: 'byte', metrics: { cost_usd: 0.01, compare_summary: {} } },
  ])
  const run = await runCompareOnce(api, {})
  assert.equal(run.errors.direct?.code, 'BYTE_PROVIDER_DOWN')
  assert.equal(run.errors.direct?.message, 'upstream 503')
  assert.equal(run.errors.byte, undefined)
  assert.equal(run.byte.cost_usd, 0.01)
})

test('runCompareOnce marks BOTH lanes on a panel-less error event; healthy runs carry {} (C7)', async () => {
  const errored = await runCompareOnce(mockApi([{ type: 'error', error: 'gateway exploded' }]), {})
  assert.equal(errored.errors.direct?.message, 'gateway exploded')
  assert.equal(errored.errors.byte?.message, 'gateway exploded')
  // a healthy stream reports an EMPTY errors object — never invented errors.
  const healthy = await runCompareOnce(
    mockApi([{ panel: 'byte', metrics: { cost_usd: 0.01, compare_summary: {} } }]),
    {},
  )
  assert.deepEqual(healthy.errors, {})
})

test('foldSamples EXCLUDES errored samples from the intervals and counts them (C7)', () => {
  const runs = [
    { direct: { cost_usd: 0.03 }, byte: { cost_usd: 0.01 }, errors: {} },
    { direct: {}, byte: {}, errors: { byte: { code: 'BYTE_UPSTREAM_TIMEOUT', message: 'x' } } },
    { direct: { cost_usd: 0.05 }, byte: { cost_usd: 0.03 }, errors: {} },
  ]
  const { samples, errors } = foldSamples(runs)
  assert.equal(errors, 1)
  assert.equal(samples.length, 2)
  const agg = aggregate(samples)
  // The errored run's zeroed panels are NOT averaged in: the mean is over the 2 clean runs
  // ((0.01+0.03)/2), not pulled toward zero by a third all-zero sample.
  assert.equal(agg.n, 2)
  assert.ok(Math.abs(agg.byte.cost.mean - 0.02) < 1e-12)
  assert.ok(Math.abs(agg.direct.cost.mean - 0.04) < 1e-12)
})

test('runSuite marks an errored prompt regressed ("lane error") and never sets its bar (C7)', async (t) => {
  const home = mkdtempSync(join(tmpdir(), 'byte-cli-suite-'))
  const prevHome = process.env.BYTE_HOME
  process.env.BYTE_HOME = home
  t.after(() => {
    if (prevHome === undefined) delete process.env.BYTE_HOME
    else process.env.BYTE_HOME = prevHome
    rmSync(home, { recursive: true, force: true })
  })

  const healthy = {
    direct: { cost_usd: 0.03 },
    byte: { cost_usd: 0.01, dominance_status: 'dominant' },
    summary: { savings_usd: 0.02, dominance_status: 'dominant' },
    errors: {},
  }
  const errored = {
    direct: {},
    byte: {},
    summary: {},
    errors: { byte: { code: 'BYTE_ATTACHMENT_NOT_READY', message: 'still extracting' } },
  }
  const runner: SuiteRunner = async (body) =>
    String((body.messages as any[])[0]?.content ?? '').includes('bad') ? errored : healthy

  const report = await runSuite({
    suite: join(home, 'suite.txt'),
    prompts: ['1\tgood prompt', '2\tbad prompt'],
    model: 'auto',
    runner,
  })
  assert.equal(report.total, 2)
  assert.equal(report.regressed, 1)
  const bad = report.results.find((r) => r.id === '2')!
  assert.equal(bad.regressed, true)
  assert.match(bad.reasons.join(' '), /lane error \(byte: BYTE_ATTACHMENT_NOT_READY\)/)
  assert.equal(bad.current.dominance, 'failed')
  // The errored prompt never records a bar: the written baseline carries only the healthy one.
  const baseline = JSON.parse(readFileSync(report.baselinePath, 'utf8'))
  assert.equal(baseline.prompts['1'].dominance, 'dominant')
  assert.equal(baseline.prompts['2'], undefined)
})

// ==========================================================================================
// C8: one token accounting. toSample/aggregate count EVERY billed token via tokensOf
// (in + out + reasoning + cached), exactly like the single-run table.
// ==========================================================================================

test('toSample/aggregate count reasoning + cached tokens via tokensOf, like the single path (C8)', () => {
  const m = { tokens_in: 10, tokens_out: 20, reasoning_tokens: 5, cached_input_tokens: 3 }
  assert.equal(tokensOf(m), 38)
  const s = toSample(m)
  assert.equal(s.tokens, 38)
  const agg = aggregate([{ direct: toSample(m), byte: toSample(m) }])
  // The aggregate token interval uses the SAME accounting as the single render — the old
  // bespoke in+out subset read 30 here and silently disagreed with the single-run table.
  assert.equal(agg.byte.tokens.mean, 38)
  assert.equal(agg.direct.tokens.mean, 38)
  // alias fields still fold (older/alternate panel shapes).
  assert.equal(tokensOf({ tokens_in: 1, tokens_out: 1, reasoning_output_tokens: 2, cached_tokens: 4 }), 8)
})

// ==========================================================================================
// Pair-basis fields read SUMMARY-FIRST (the reconciled basis); panels are the fallback.
// ==========================================================================================

test('metricsFromRun reads SUMMARY-FIRST for every pair-basis field', () => {
  // Conflicting panel-vs-summary values: the reconciled summary wins on all five fields.
  const m = metricsFromRun({
    byte: { dominance_status: 'dominant', accuracy_lift: 0.5, savings_usd: 9, savings_pct: 90, latency_saved_ms: 900 },
    summary: { dominance_status: 'partial', accuracy_lift_fraction: 0.03, savings_usd: 0.02, savings_pct: 40, latency_saved_ms: 50 },
  })
  assert.equal(m.dominance, 'partial')
  assert.equal(m.accuracy_lift, 0.03)
  assert.equal(m.savings_usd, 0.02)
  assert.equal(m.savings_pct, 40)
  assert.equal(m.latency_saved_ms, 50)
})

test('metricsFromRun prefers the unit-named accuracy_lift_fraction over the legacy key', () => {
  const m = metricsFromRun({ byte: {}, summary: { accuracy_lift_fraction: 0.07, accuracy_lift: 7 } })
  assert.equal(m.accuracy_lift, 0.07)
  // and the legacy summary key still reads when the fraction field is absent.
  assert.equal(metricsFromRun({ byte: {}, summary: { accuracy_lift: 0.05 } }).accuracy_lift, 0.05)
})

// ==========================================================================================
// C14: compare --attach. Upload → await readiness → carry ids; render attachments_used.
// The api surface is structural, so a plain mock object drives the whole flow.
// ==========================================================================================

test('resolveAttachmentIds uploads, awaits readiness, and returns ids in order (C14)', async () => {
  const events: string[] = []
  const api = {
    async uploadAttachment(filePath: string) {
      events.push(`upload:${filePath}`)
      return { id: `att_${filePath}`, status: 'extracting' }
    },
    async waitAttachmentReady(id: string | number) {
      events.push(`wait:${id}`)
      return { id, status: 'ready' }
    },
  }
  const ids = await resolveAttachmentIds(api, ['a.pdf', 'b.pdf'])
  assert.deepEqual(ids, ['att_a.pdf', 'att_b.pdf'])
  // Readiness is awaited per file BEFORE the next upload: strict upload→ready ordering, so a
  // failure surfaces before more work (or any compare dispatch) happens.
  assert.deepEqual(events, ['upload:a.pdf', 'wait:att_a.pdf', 'upload:b.pdf', 'wait:att_b.pdf'])
})

test('resolveAttachmentIds refuses an upload row with no id (C14)', async () => {
  const api = {
    async uploadAttachment() {
      return { status: 'extracting' } // no id: the compare must NOT silently run doc-less
    },
    async waitAttachmentReady(): Promise<any> {
      throw new Error('must not be reached')
    },
  }
  await assert.rejects(resolveAttachmentIds(api, ['x.pdf']), (err: any) => {
    assert.match(String(err?.message), /returned no id/)
    assert.equal(err?.exit, 2)
    return true
  })
})

test('resolveAttachmentIds propagates the readiness failure (the exit-2 path) (C14)', async () => {
  const api = {
    async uploadAttachment() {
      return { id: 'att_1' }
    },
    async waitAttachmentReady(): Promise<any> {
      throw new ByteError('not ready', 'BYTE_ATTACHMENT_NOT_READY', 2)
    },
  }
  await assert.rejects(resolveAttachmentIds(api, ['x.pdf']), (err: any) => {
    assert.equal(err?.code, 'BYTE_ATTACHMENT_NOT_READY')
    assert.equal(err?.exit, 2)
    return true
  })
})

test('withAttachmentIds carries ids onto the compare body; empty ids leave it untouched (C14)', () => {
  const body = { messages: [{ role: 'user', content: 'q' }], model: 'auto' }
  const withIds = withAttachmentIds(body, ['att_1', 'att_2'])
  assert.deepEqual((withIds as any).attachment_ids, ['att_1', 'att_2'])
  // the original body is never mutated, and the no-attach path returns it as-is.
  assert.equal((body as any).attachment_ids, undefined)
  assert.equal(withAttachmentIds(body, []), body)
})

test('attachmentsLine renders filename/sha/delivered_tokens and omits absent fields (C14)', () => {
  const full = attachmentsLine([{ id: 'att_1', sha256: 'a1b2c3d4e5f6', filename: 'term_sheet.pdf', delivered_tokens: 4412 }])
  assert.equal(full, 'term_sheet.pdf · sha a1b2c3d4 · 4412 tok delivered')
  // absent fields are omitted — never an "undefined" in the render.
  assert.equal(attachmentsLine([{ id: 'att_2' }]), 'att_2')
  assert.ok(!attachmentsLine([{ id: 'att_2' }]).includes('undefined'))
  // multiple rows join on a comma; a malformed row never throws.
  assert.equal(attachmentsLine([{ filename: 'a.pdf' }, null]), 'a.pdf, attachment')
  // a delivered_tokens of 0 still renders (a lane that saw NONE of the doc is the headline).
  assert.equal(attachmentsLine([{ filename: 'a.pdf', delivered_tokens: 0 }]), 'a.pdf · 0 tok delivered')
})
