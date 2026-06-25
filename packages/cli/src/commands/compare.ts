import { basename } from 'node:path'

import { Args, Flags } from '@oclif/core'

import { BaseCommand } from '../base'
import type { ByteApi } from '../lib/api'
import {
  loadSuite,
  runSuite,
  formatSuiteText,
  type LaneError,
  type LaneErrors,
  type SuiteRunner,
} from '../lib/compare-suite'
import { ByteError } from '../lib/errors'
import { fmtUsd, num } from '../lib/output'
import { interactive } from '../lib/tty'
import * as ui from '../lib/ui'

// BV-059: money renders through the ONE shared formatter (lib/output.fmtUsd) so a cost in
// `compare` is byte-identical to the same cost in requests/metrics/usage/dash. The old local
// `toFixed(6)` formatter is gone; it printed a different number of decimals than every other
// command for the same value.
const usd = (v: unknown): string => fmtUsd(num(v))
// BV-071: count every billed token, not just prompt+completion. A reasoning model also bills
// reasoning_tokens, and a cache hit bills cached_input_tokens; omitting them undercounts the
// real token spend behind the comparison. Each field is read defensively (0 when absent), and
// known aliases are accepted so an older/alternate panel shape still totals correctly.
// Exported (C8): toSample/aggregate use THIS same accounting for --samples, so the token
// column means one thing across the single and multi-sample renders.
export const tokensOf = (m: any): number =>
  num(m?.tokens_in) +
  num(m?.tokens_out) +
  num(m?.reasoning_tokens ?? m?.reasoning_output_tokens) +
  num(m?.cached_input_tokens ?? m?.cached_tokens)
const pad = (s: string, n: number): string => s.padEnd(n)

// A stable top-level discriminator for `compare --json`. BV-066: the JSON shape used to change
// silently with --samples / --suite (three mutually-exclusive top-level shapes with no marker),
// so a script had to special-case each. Every --json path now returns { mode, result } where
// `mode` names the shape and `result` carries the payload that path always produced.
export type CompareJsonMode = 'single' | 'samples' | 'suite'
export interface CompareJson<T = unknown> {
  mode: CompareJsonMode
  result: T
}
export const jsonEnvelope = <T>(mode: CompareJsonMode, result: T): CompareJson<T> => ({ mode, result })

const QUALITY_PASS = new Set(['quality_held', 'quality_improved', 'passed_verification'])

const hasValue = (v: unknown): boolean =>
  typeof v === 'string' ? v.trim().length > 0 : v !== undefined && v !== null

// The gateway scores each lane's quality in isolation; a soft "failed_verification" means
// an automated claim check was inconclusive, not that the answer is wrong or worse than
// direct. Render it as unverified rather than a scary raw state.
const qualityLabel = (s: string): string => {
  switch (s) {
    case 'quality_held':
    case 'quality_improved':
    case 'passed_verification':
      return 'held'
    case 'failed_verification':
      return 'unverified (auto-check inconclusive)'
    case 'review':
      return 'needs review'
    case 'failed_guard':
      return 'failed — output unusable'
    case 'not_measured':
      return 'not measured'
    default:
      return s
  }
}

// The one-line verdict under the single-run table, over the FULL dominance vocabulary (C5).
// The old renderer knew only dominant/regressed and folded every other state into the
// cheaper/faster heuristic, so a FAILED pair (a lane errored — nothing was compared) read as
// a calm "Neutral" and a PARTIAL win read as no difference. Every state is now honest:
//   dominant      green  — clean sweep (cheaper, faster, quality held)
//   partial       yellow — Byte wins on one axis, not all of them
//   regressed     red    — direct was the better choice
//   failed        red    — a lane errored; loud, NEVER "Neutral"
//   baseline      muted  — this run IS the reference measurement; nothing to claim
//   not_measured  muted  — no quality verdict exists for this pair
// "cheaper" gates on savings_usd > 0 (C12): a rounding-artifact savings_pct with zero real
// dollars must not claim a win; the pct is display only (and a sub-half-percent win renders
// the bare word rather than a misleading "0% cheaper"). When the summary flags
// content_divergence_risk (the lanes may not have answered the same input), EVERY verdict
// carries the divergence suffix: a win over divergent content is not a win to trust unqualified.
export const verdictLine = (
  dominance: string,
  quality: string,
  savingsUsd: number,
  savingsPct: number,
  latencySaved: number,
  divergence = false,
): string => {
  const suffix = divergence
    ? ui.theme.warn(' · content divergence risk — lanes may have answered different inputs')
    : ''
  if (dominance === 'failed') return ui.theme.bad('Comparison failed — a lane errored') + suffix
  if (dominance === 'dominant') return ui.theme.ok('Byte wins — cheaper, faster, quality held') + suffix
  if (dominance === 'partial') {
    return ui.theme.warn('Byte wins on one axis — partial dominance, not a clean sweep') + suffix
  }
  if (dominance === 'regressed') return ui.theme.bad('Regressed — direct was the better choice here') + suffix
  if (dominance === 'baseline') return ui.theme.muted('Baseline — reference measurement only, no verdict') + suffix
  if (dominance === 'not_measured') return ui.theme.muted('Not measured — no quality verdict for this pair') + suffix
  const cheaper = savingsUsd > 0
  const faster = latencySaved > 0
  const held = QUALITY_PASS.has(quality)
  if (cheaper || faster) {
    const wins = [
      cheaper ? (savingsPct >= 0.5 ? `${savingsPct.toFixed(0)}% cheaper` : 'cheaper') : '',
      faster ? `${Math.abs(latencySaved)}ms faster` : '',
    ].filter(Boolean).join(', ')
    return ui.theme.ok(`Byte wins — ${wins}`) + (held ? '' : ui.theme.muted(' · quality unverified')) + suffix
  }
  return ui.theme.muted('Neutral — no clear difference') + suffix
}

// --- statistics for multi-sample runs -------------------------------------------------

// Two-sided 95% Student-t critical values by degrees of freedom (n-1). Small-sample exact
// values; for df beyond the table we converge to the normal 1.96. Used to widen the CI
// honestly when only a handful of samples are taken.
const T95: Record<number, number> = {
  1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
  9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 25: 2.06, 30: 2.042, 40: 2.021, 60: 2.0, 120: 1.98,
}
const T95_KEYS = Object.keys(T95).map(Number).sort((a, b) => a - b)

// BV-010: an interpolated df must NOT round UP to the next tabulated row. The t value FALLS as
// df rises, so taking the higher row yields a SMALLER critical value and an over-narrow CI,
// the exact opposite of "no weak win". For a df between two rows we LINEARLY INTERPOLATE
// between the bracketing tabulated values (conservative and accurate); a df above the table
// converges toward the normal 1.96. An exact-table df returns its value verbatim.
export function tCritical95(df: number): number {
  if (df <= 0) return 0
  if (T95[df] !== undefined) return T95[df]
  // Below the smallest tabulated df (df<1, non-integer): use the largest critical value we have.
  if (df < T95_KEYS[0]) return T95[T95_KEYS[0]]
  // Above the largest tabulated df: interpolate toward the asymptotic normal 1.96.
  const last = T95_KEYS[T95_KEYS.length - 1]
  if (df >= last) {
    const tLast = T95[last]
    if (tLast <= 1.96) return 1.96
    // Decay the remaining (tLast - 1.96) gap geometrically with df past the last row, so the
    // value strictly shrinks toward 1.96 without ever undershooting it.
    return 1.96 + (tLast - 1.96) * (last / df)
  }
  // Bracketed: find lo < df < hi among the tabulated keys and interpolate linearly.
  let lo = T95_KEYS[0]
  let hi = last
  for (let i = 0; i < T95_KEYS.length - 1; i++) {
    if (df > T95_KEYS[i] && df < T95_KEYS[i + 1]) {
      lo = T95_KEYS[i]
      hi = T95_KEYS[i + 1]
      break
    }
  }
  const frac = (df - lo) / (hi - lo)
  return T95[lo] + frac * (T95[hi] - T95[lo])
}

export interface Interval {
  mean: number
  ci: number // half-width of the 95% confidence interval (mean ± ci)
  n: number
  // BV-070: present (and false) ONLY when the sample carried a non-finite value (NaN/±Infinity)
  // or the variance overflowed, so mean/ci could not be computed honestly. A consumer reads this
  // explicit marker instead of mistaking a null/NaN-serialized mean or a zeroed ci for a real
  // measurement. Absent on every valid interval (the common path's shape is unchanged).
  valid?: boolean
}

// Mean and 95% confidence half-width (t-interval) of a sample. With a single observation the CI
// is undefined, so ci is 0, and the single-sample path renders exactly as before.
//
// BV-070: a NaN/±Infinity in the sample (or a variance that overflows to a non-finite number on
// extreme inputs like [1e300, -1e300]) used to produce a NaN mean/ci that serialized to `null`
// in --json, which a CI consumer could mis-read as 0. We now REJECT a non-finite sample up front
// and GUARD every computed statistic with Number.isFinite, returning an explicit { valid: false }
// marker (mean/ci forced to 0) so a degraded interval is unmistakable rather than silently null.
export function tInterval(values: number[]): Interval {
  const n = values.length
  if (n === 0) return { mean: 0, ci: 0, n: 0 }
  // A single non-finite observation taints the whole statistic; flag it explicitly.
  if (values.some((v) => !Number.isFinite(v))) return { mean: 0, ci: 0, n, valid: false }
  const mean = values.reduce((s, v) => s + v, 0) / n
  if (!Number.isFinite(mean)) return { mean: 0, ci: 0, n, valid: false }
  if (n === 1) return { mean, ci: 0, n }
  const variance = values.reduce((s, v) => s + (v - mean) ** 2, 0) / (n - 1)
  const sd = Math.sqrt(variance)
  const se = sd / Math.sqrt(n)
  const ci = tCritical95(n - 1) * se
  // Variance/se can overflow to ±Infinity (and ci to NaN) on extreme-magnitude inputs; guard it.
  if (!Number.isFinite(ci)) return { mean, ci: 0, n, valid: false }
  return { mean, ci, n }
}

export interface SampleMetrics {
  cost_usd: number
  latency_ms: number
  tokens_in: number
  tokens_out: number
  // C8: EVERY billed token (in + out + reasoning + cached) via tokensOf — the same accounting
  // the single-run table prints, so the --samples token interval is comparable to it.
  tokens: number
  savings_usd: number
  savings_pct: number
  latency_saved_ms: number
  accuracy_lift: number
  dominance_status: string
}

export interface Aggregate {
  n: number
  direct: { cost: Interval; latency: Interval; tokens: Interval }
  byte: { cost: Interval; latency: Interval; tokens: Interval }
  savingsUsd: Interval
  savingsPct: Interval
  latencySavedMs: Interval
  accuracyLift: Interval
  winRate: number // fraction of samples where Byte was cheaper or faster (and not regressed)
  dominance: Record<string, number> // distribution of dominance_status across samples
}

// Fold a metrics value off an SSE panel into a flat, numeric sample. Missing fields read
// as 0 / 'n/a' so a partial panel never throws.
export function toSample(m: any): SampleMetrics {
  return {
    cost_usd: num(m?.cost_usd),
    latency_ms: num(m?.latency_ms),
    tokens_in: num(m?.tokens_in),
    tokens_out: num(m?.tokens_out),
    // C8: count reasoning + cached tokens exactly as the single-run render does. The old
    // bespoke in+out subset undercounted reasoning models and cache hits in --samples only.
    tokens: tokensOf(m),
    savings_usd: num(m?.savings_usd),
    savings_pct: num(m?.savings_pct),
    latency_saved_ms: num(m?.latency_saved_ms),
    // C4: the unit-named fraction field wins over the legacy ambiguous name when present.
    accuracy_lift: num(m?.accuracy_lift_fraction ?? m?.accuracy_lift),
    dominance_status: String(m?.dominance_status ?? 'n/a'),
  }
}

// Aggregate N paired (direct, byte) samples into means with 95% CIs, a win-rate, and the
// dominance distribution. Win = Byte cheaper or faster on that sample and not regressed.
export function aggregate(samples: Array<{ direct: SampleMetrics; byte: SampleMetrics }>): Aggregate {
  const n = samples.length
  const col = (sel: (s: { direct: SampleMetrics; byte: SampleMetrics }) => number): number[] => samples.map(sel)
  const dominance: Record<string, number> = {}
  let wins = 0
  for (const s of samples) {
    const d = s.byte.dominance_status || 'n/a'
    dominance[d] = (dominance[d] ?? 0) + 1
    const cheaper = s.byte.savings_usd > 0 || s.byte.savings_pct > 0
    const faster = s.byte.latency_saved_ms > 0
    if (d !== 'regressed' && (cheaper || faster)) wins += 1
  }
  return {
    n,
    direct: {
      cost: tInterval(col((s) => s.direct.cost_usd)),
      latency: tInterval(col((s) => s.direct.latency_ms)),
      // C8: the token interval aggregates tokensOf (every billed token), not a bespoke
      // in+out subset that disagreed with the single-run table over the same panels.
      tokens: tInterval(col((s) => s.direct.tokens)),
    },
    byte: {
      cost: tInterval(col((s) => s.byte.cost_usd)),
      latency: tInterval(col((s) => s.byte.latency_ms)),
      tokens: tInterval(col((s) => s.byte.tokens)),
    },
    savingsUsd: tInterval(col((s) => s.byte.savings_usd)),
    savingsPct: tInterval(col((s) => s.byte.savings_pct)),
    latencySavedMs: tInterval(col((s) => s.byte.latency_saved_ms)),
    accuracyLift: tInterval(col((s) => s.byte.accuracy_lift)),
    winRate: n ? wins / n : 0,
    dominance,
  }
}

// Fold any error shape a lane can stream into one {code, message} (C7). The designed
// contract is a per-panel `status:"error"` + `error_code` on the metrics; the same lane
// failure can also arrive as a top-level status on the event, a dedicated SSE error event
// ({type|event:"error"}), or an `error` string/object. Every field is read defensively;
// anything that is not error-shaped returns undefined, so keepalives and healthy panels
// never trip it.
const laneErrorFrom = (event: any): LaneError | undefined => {
  const m = event?.metrics
  const eventCode = hasValue(event?.error_code) ? event.error_code : undefined
  const metricsCode = hasValue(m?.error_code) ? m.error_code : undefined
  const raw = event?.error ?? m?.error
  const rawHasValue = typeof raw === 'string' ? raw.trim().length > 0 : raw !== undefined && raw !== null
  const errored =
    event?.status === 'error' ||
    m?.status === 'error' ||
    event?.type === 'error' ||
    event?.event === 'error' ||
    rawHasValue ||
    eventCode !== undefined ||
    metricsCode !== undefined
  if (!errored) return undefined
  const rawObj = raw && typeof raw === 'object' ? (raw as Record<string, unknown>) : undefined
  const code = String(eventCode ?? metricsCode ?? (hasValue(rawObj?.code) ? rawObj?.code : undefined) ?? 'BYTE_LANE_ERROR')
  const message = String(
    (typeof raw === 'string' && raw) ||
      (typeof rawObj?.message === 'string' && rawObj.message) ||
      m?.error_message ||
      event?.message ||
      code,
  )
  return { code, message }
}

// One direct-vs-Byte SSE pass. Collects the per-lane metrics panels, the compare_summary the
// gateway attaches to the byte panel, and any per-lane ERRORS (C7: the old fold dropped
// error events on the floor, so an errored lane rendered as a confident all-zero panel).
// The first error per lane wins (the root cause); an error event without a recognizable
// panel taints BOTH lanes, because the pair as a whole was not compared. Callers that
// destructure only {direct, byte, summary} are unaffected.
export async function runCompareOnce(
  api: { compareStream(body: Record<string, unknown>): AsyncGenerator<any> },
  body: Record<string, unknown>,
): Promise<{ direct: any; byte: any; summary: any; errors: LaneErrors }> {
  const panels: Record<string, any> = {}
  const errors: LaneErrors = {}
  for await (const event of api.compareStream(body)) {
    const panel = String(event?.panel || '')
    if (event?.metrics && (panel === 'direct' || panel === 'byte')) panels[panel] = event.metrics
    const err = laneErrorFrom(event)
    if (err) {
      const lanes = panel === 'direct' || panel === 'byte' ? ([panel] as const) : (['direct', 'byte'] as const)
      for (const lane of lanes) errors[lane] = errors[lane] ?? err
    }
  }
  const byte = panels.byte || {}
  return { direct: panels.direct || {}, byte, summary: byte.compare_summary || {}, errors }
}

// Split N raw compare runs into clean samples + an errored count (C7). An errored run is
// EXCLUDED from every interval — folding its zeroed panels into the means would bias every
// CI toward zero — and only counted, so the render reports an explicit "errors k/N" instead
// of silently widening confident statistics over garbage.
export function foldSamples(
  runs: Array<{ direct: any; byte: any; errors?: LaneErrors }>,
): { samples: Array<{ direct: SampleMetrics; byte: SampleMetrics }>; errors: number } {
  const samples: Array<{ direct: SampleMetrics; byte: SampleMetrics }> = []
  let errors = 0
  for (const run of runs) {
    if (run.errors?.direct || run.errors?.byte) {
      errors += 1
      continue
    }
    samples.push({ direct: toSample(run.direct), byte: toSample(run.byte) })
  }
  return { samples, errors }
}

// --- attachments (C14: compare --attach) ----------------------------------------------

// How long to await one attachment's extraction before refusing to compare. PDFs extract
// synchronously at upload; async media kinds can take a while — generous, but bounded, so a
// stuck extraction surfaces as a loud error instead of an eternal spinner.
const ATTACH_READY_TIMEOUT_MS = 120_000

// Upload each --attach file and await extraction readiness, in argument order, so the
// returned ids line up with what the user passed. The api is structural (upload + wait), so
// tests drive it with a mock. A row with no id is a hard usage-class error: silently
// dropping it would re-create the doc-less-lane incident this flag exists to prevent.
// Readiness failures propagate from the api layer as exit-2 ByteErrors carrying the row's
// error_code (failed) or BYTE_ATTACHMENT_NOT_READY (timeout).
export async function resolveAttachmentIds(
  api: {
    uploadAttachment(filePath: string): Promise<any>
    waitAttachmentReady(id: string | number, timeoutMs?: number): Promise<any>
  },
  files: string[],
  onProgress?: (label: string) => void,
): Promise<string[]> {
  const ids: string[] = []
  for (const [i, file] of files.entries()) {
    onProgress?.(`Uploading ${basename(file)} (${i + 1}/${files.length})…`)
    const row = await api.uploadAttachment(file)
    const id = row?.id ?? row?.attachment_id
    if (id === undefined || id === null || String(id) === '') {
      throw new ByteError(`Attachment upload for ${file} returned no id.`, 'BYTE_ATTACHMENT_UPLOAD', 2)
    }
    onProgress?.(`Extracting ${basename(file)} (${i + 1}/${files.length})…`)
    await api.waitAttachmentReady(id, ATTACH_READY_TIMEOUT_MS)
    ids.push(String(id))
  }
  return ids
}

// Carry the resolved attachment ids onto a compare body. Pure + exported for tests; an
// empty id list returns the body untouched, so the no-attach path is byte-identical.
export const withAttachmentIds = (body: Record<string, unknown>, ids: string[]): Record<string, unknown> =>
  ids.length ? { ...body, attachment_ids: ids } : body

// One human line for a lane's attachments_used rows ([{id, sha256, filename,
// delivered_tokens}]). Defensive by contract: absent fields are omitted (never an
// "undefined" in the render), a malformed row never throws, and the caller only prints a
// lane's line when its array is non-empty.
export const attachmentsLine = (rows: any[]): string =>
  rows
    .map((r) => {
      const bits: string[] = [String(r?.filename || r?.id || 'attachment')]
      if (r?.sha256) bits.push(`sha ${String(r.sha256).slice(0, 8)}`)
      if (r?.delivered_tokens !== undefined && r?.delivered_tokens !== null) {
        bits.push(`${num(r.delivered_tokens)} tok delivered`)
      }
      return bits.join(' · ')
    })
    .join(', ')

// Defensive array read for the per-lane attachments_used fields: anything non-array (absent,
// null, a stray object) renders as "no lines" rather than a crash.
const asArray = (v: unknown): any[] => (Array.isArray(v) ? v : [])

// BV-070: a degraded interval (a non-finite value was in the sample) renders an explicit marker
// in the human view too, so a reader never sees a confident "0 ± 0" standing in for a number we
// could not compute. A valid interval renders mean ± ci (n>1) or the bare mean (n<=1) as before.
const ci = (i: Interval, fmt: (v: number) => string): string =>
  i.valid === false ? 'n/a (non-finite sample)' : i.n > 1 ? `${fmt(i.mean)} ± ${fmt(i.ci)}` : fmt(i.mean)

export default class Compare extends BaseCommand {
  static description = 'Prove the win: run a prompt direct vs through Byte and compare cost, latency, and quality.'

  static examples = [
    '<%= config.bin %> compare "Summarize the latest release notes"',
    '<%= config.bin %> compare "Refactor this function" --model byte-2-deepseek-chat',
    '<%= config.bin %> compare "Explain this trace" --samples 5',
    '<%= config.bin %> compare "Summarize this document in pointers" --attach ./report.pdf',
    '<%= config.bin %> compare --suite ./prompts.txt --json',
  ]

  static args = {
    prompt: Args.string({ description: 'Prompt to run on both lanes', required: false }),
  }

  static flags = {
    model: Flags.string({ description: 'Model id (byte alias) or "auto"', default: 'auto' }),
    samples: Flags.integer({ description: 'Run the comparison N times and report mean ± 95% CI', default: 1, min: 1 }),
    suite: Flags.string({ description: 'Path to a prompt set; runs each, flags regressions vs saved baselines' }),
    'update-baseline': Flags.boolean({ description: 'With --suite: overwrite the saved baselines with this run', default: false }),
    attach: Flags.string({
      description: 'Attach a local file to the comparison (repeatable). Uploads it, waits until extraction is ready, and carries its attachment id on every compare body.',
      multiple: true,
    }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(Compare)
    await this.requireToken(flags)
    const api = this.api(flags)
    // C14: --attach. Upload + await readiness BEFORE any lane runs, so a comparison can
    // never dispatch while a document is still extracting (the wrong-document incident
    // class); the ids ride every compare body this invocation sends (single/--samples/--suite
    // all share the runner).
    const attachmentIds = await this.prepareAttachments(api, flags)
    const runner: SuiteRunner = (body) => runCompareOnce(api, withAttachmentIds(body, attachmentIds))

    if (flags.suite) return this.runSuite(flags, runner)

    if (!args.prompt) {
      this.error('Provide a prompt, or use --suite <file>.', { code: 'BYTE_USAGE', exit: 2 })
    }
    const body = { messages: [{ role: 'user', content: args.prompt }], model: flags.model }

    if (flags.samples > 1) return this.runSamples(flags, runner, body)
    return this.runSingle(flags, runner, body)
  }

  // Upload every --attach file and await extraction readiness, with spinner feedback when
  // interactive. A readiness failure throws the api layer's exit-2 ByteError (the row's
  // error_code on failed; BYTE_ATTACHMENT_NOT_READY on timeout) before a token is spent.
  private async prepareAttachments(api: ByteApi, flags: Record<string, any>): Promise<string[]> {
    const files = (flags.attach as string[] | undefined) ?? []
    if (files.length === 0) return []
    const spin = !this.jsonEnabled() && interactive() ? await ui.spinner() : null
    spin?.start(`Preparing ${files.length} attachment(s)…`)
    let ready = false
    try {
      const ids = await resolveAttachmentIds(api, files, (label) => spin?.message(label))
      ready = true
      return ids
    } finally {
      spin?.stop(ready ? 'Attachments ready' : 'Attachment preparation failed')
    }
  }

  // Single-sample path. A healthy run's output is byte-for-byte the same as before the
  // error-honesty work; an errored lane is now LOUD instead of a confident zero table.
  private async runSingle(flags: Record<string, any>, runner: SuiteRunner, body: Record<string, unknown>): Promise<unknown> {
    const spin = !this.jsonEnabled() && interactive() ? await ui.spinner() : null
    spin?.start('Running the prompt direct and through Byte…')
    let result: { direct: any; byte: any; summary: any; errors?: LaneErrors }
    try {
      result = await runner(body)
    } finally {
      spin?.stop('Comparison complete')
    }
    const { direct, byte, summary } = result
    const errors: LaneErrors = result.errors ?? {}
    const errored = Boolean(errors.direct || errors.byte)
    // C7: a lane error means nothing was actually compared. Fail loudly and machine-visibly
    // on EVERY output mode: a non-zero exit (6 — upstream-failure class) and the per-lane
    // errors carried in the payload, under --json too.
    if (errored) process.exitCode = 6
    const payload = { direct, byte, summary, errors }

    if (this.jsonEnabled()) return jsonEnvelope('single', payload)

    if (errored) {
      // Per-panel error lines + the explicit failed verdict ARE the render: never print the
      // confident zero table or a calm "Neutral" over a pair that was not compared.
      this.log('')
      if (errors.direct) {
        this.log(`  ${ui.theme.bad(`Direct lane error  ${errors.direct.code} — ${errors.direct.message}`)}`)
      }
      if (errors.byte) {
        this.log(`  ${ui.theme.bad(`Byte lane error    ${errors.byte.code} — ${errors.byte.message}`)}`)
      }
      this.log(`  Verdict    ${verdictLine('failed', 'not_measured', 0, 0, 0, Boolean(summary.content_divergence_risk))}`)
      this.log('')
      return jsonEnvelope('single', payload)
    }

    // Neither lane produced a metrics panel: same guidance as before the refactor.
    if (Object.keys(direct).length === 0 && Object.keys(byte).length === 0) {
      this.log('No comparison result was produced. Make sure a provider and model alias are configured (`bytevion setup`).')
      return jsonEnvelope('single', payload)
    }

    // Pair-basis fields read SUMMARY-FIRST: the gateway's reconciliation pass writes
    // compare_summary on ONE basis, while the per-panel copies can be stale request-time
    // values. The byte panel stays as the fallback so an older server still renders, and
    // every field is read defensively (absent → 0 / 'n/a', never a crash).
    const savings = num(summary.savings_usd ?? byte.savings_usd)
    const savingsPct = num(summary.savings_pct ?? byte.savings_pct)
    const latencySaved = num(summary.latency_saved_ms ?? byte.latency_saved_ms)
    const dominance = String(summary.dominance_status || byte.dominance_status || 'n/a')
    const quality = String(byte.quality_guard_state || 'not_measured')
    const accuracyLift = num(summary.accuracy_lift_fraction ?? summary.accuracy_lift ?? byte.accuracy_lift)
    const divergence = Boolean(summary.content_divergence_risk)

    this.log('')
    this.log(`  ${pad('', 16)}${pad('Direct', 18)}Byte`)
    this.log(`  ${pad('Cost', 16)}${pad(usd(direct.cost_usd), 18)}${usd(byte.cost_usd)}`)
    this.log(`  ${pad('Latency (ms)', 16)}${pad(String(num(direct.latency_ms)), 18)}${num(byte.latency_ms)}`)
    this.log(`  ${pad('Tokens', 16)}${pad(String(tokensOf(direct)), 18)}${tokensOf(byte)}`)
    this.log('')
    // BV-065: ASCII '-' (not U+2212) so `grep -- -89`, awk, and diff match, and copy/paste is
    // plain. A positive saving prints "-89 ms" (latency went down); a regression prints "+12 ms".
    const sign = latencySaved >= 0 ? '-' : '+'
    this.log(`  Savings    ${usd(savings)} (${savingsPct.toFixed(1)}%)`)
    this.log(`  Latency    ${sign}${Math.abs(latencySaved)} ms`)
    this.log(`  Accuracy   ${this.accuracyLabel(accuracyLift)}`)
    this.log(`  Quality    ${qualityLabel(quality)}`)
    this.log(`  Verdict    ${verdictLine(dominance, quality, savings, savingsPct, latencySaved, divergence)}`)
    // C14: per-lane attachments_used under the verdict — the proof of WHAT each lane saw
    // (filename/sha/delivered tokens, so a lane-coverage gap is visible at a glance).
    // Summary-first with a per-panel fallback; rendered ONLY when the server emits the
    // fields, so an older gateway's output is byte-identical to before.
    const directAtt = asArray(summary.direct_attachments_used ?? direct.attachments_used)
    const byteAtt = asArray(summary.byte_attachments_used ?? byte.attachments_used)
    if (directAtt.length > 0) this.log(`  Attached   ${pad('direct', 8)}${attachmentsLine(directAtt)}`)
    if (byteAtt.length > 0) this.log(`  Attached   ${pad('byte', 8)}${attachmentsLine(byteAtt)}`)
    this.log('')

    return jsonEnvelope('single', payload)
  }

  // Multi-sample path. Runs the SSE compare N×, aggregates to mean ± 95% CI, and surfaces
  // win-rate, accuracy lift, and the dominance distribution. Errored samples are EXCLUDED
  // from every interval and reported as an explicit errors k/N count (C7).
  private async runSamples(flags: Record<string, any>, runner: SuiteRunner, body: Record<string, unknown>): Promise<unknown> {
    const n = flags.samples as number
    const spin = !this.jsonEnabled() && interactive() ? await ui.spinner() : null
    spin?.start(`Running the comparison ${n}×…`)
    const runs: Array<{ direct: any; byte: any; errors?: LaneErrors }> = []
    try {
      for (let i = 0; i < n; i++) {
        spin?.message(`Sample ${i + 1}/${n}…`)
        runs.push(await runner(body))
      }
    } finally {
      spin?.stop('Comparison complete')
    }

    // C7: an errored sample's zeroed panels would bias every mean/CI toward zero; fold only
    // the clean runs into the statistics and count the rest honestly.
    const { samples, errors } = foldSamples(runs)
    const agg = aggregate(samples)
    // Not one clean sample: there is no statistic to stand behind — upstream-failure exit.
    if (n > 0 && errors === n) process.exitCode = 6
    const payload = { samples: agg.n, requested: n, errors, aggregate: agg }
    if (this.jsonEnabled()) return jsonEnvelope('samples', payload)

    this.log('')
    this.log(`  ${agg.n} samples · mean ± 95% CI`)
    this.log(`  ${pad('', 16)}${pad('Direct', 22)}Byte`)
    this.log(`  ${pad('Cost', 16)}${pad(ci(agg.direct.cost, usd), 22)}${ci(agg.byte.cost, usd)}`)
    this.log(`  ${pad('Latency (ms)', 16)}${pad(ci(agg.direct.latency, (v) => v.toFixed(0)), 22)}${ci(agg.byte.latency, (v) => v.toFixed(0))}`)
    this.log(`  ${pad('Tokens', 16)}${pad(ci(agg.direct.tokens, (v) => v.toFixed(0)), 22)}${ci(agg.byte.tokens, (v) => v.toFixed(0))}`)
    this.log('')
    this.log(`  Savings    ${ci(agg.savingsUsd, usd)} (${ci(agg.savingsPct, (v) => `${v.toFixed(1)}%`)})`)
    // BV-065: ASCII '-' for the saved-latency sign so the line greps/diffs cleanly.
    this.log(`  Latency    ${ci(agg.latencySavedMs, (v) => `${v >= 0 ? '-' : '+'}${Math.abs(Math.round(v))} ms`)} saved`)
    this.log(`  Accuracy   ${ci(agg.accuracyLift, (v) => this.accuracyLabel(v))}`)
    // The win-rate fraction is over the CLEAN samples (agg.n), never the requested n: with
    // exclusions the two differ, and the old denominator would misstate the rate's basis.
    this.log(`  Win rate   ${(agg.winRate * 100).toFixed(0)}% (${Math.round(agg.winRate * agg.n)}/${agg.n})`)
    this.log(`  Dominance  ${this.dominanceLine(agg.dominance)}`)
    if (errors > 0) {
      this.log(`  ${ui.theme.bad(`Errors     ${errors}/${n} sample(s) errored — excluded from every interval`)}`)
    }
    this.log('')

    return jsonEnvelope('samples', payload)
  }

  // --suite: run a prompt set, diff each against its saved baseline, flag regressions.
  private async runSuite(flags: Record<string, any>, runner: SuiteRunner): Promise<unknown> {
    let prompts: string[]
    try {
      prompts = loadSuite(flags.suite)
    } catch (err: any) {
      this.error(err?.message ?? `Could not read suite ${flags.suite}`, { code: 'BYTE_SUITE_READ', exit: 2 })
    }
    if (prompts.length === 0) {
      this.error(`Suite ${flags.suite} has no prompts.`, { code: 'BYTE_SUITE_EMPTY', exit: 2 })
    }

    const spin = !this.jsonEnabled() && interactive() ? await ui.spinner() : null
    spin?.start(`Running ${prompts.length} suite prompt(s)…`)
    let report
    try {
      report = await runSuite({
        suite: flags.suite,
        prompts,
        model: flags.model,
        runner,
        updateBaseline: Boolean(flags['update-baseline']),
        onProgress: (i, total) => spin?.message(`Prompt ${i}/${total}…`),
      })
    } finally {
      spin?.stop('Suite complete')
    }

    // BV-063: a baseline-less FIRST run records the bar but gates NOTHING, so a pipeline that
    // keys on the exit code would pass trivially (a false green). Make that case a distinct
    // non-zero exit (3) so CI can tell "recorded, did not gate" apart from a real pass (0) and a
    // regression (4). An explicit --update-baseline is an intentional refresh and stays exit 0.
    const recordedWithoutGating = !report.baselineExisted && !Boolean(flags['update-baseline'])
    if (report.regressed > 0) process.exitCode = 4
    else if (recordedWithoutGating) process.exitCode = 3

    // BV-066: wrap the report in the stable { mode, result } discriminator so a --json consumer
    // reads one shape across the single / samples / suite paths.
    if (this.jsonEnabled()) return jsonEnvelope('suite', report)
    this.log(formatSuiteText(report))
    if (recordedWithoutGating) {
      this.log('  First run: baseline recorded, nothing gated yet (exit 3). Re-run to gate against it.')
    }
    return report
  }

  private accuracyLabel(lift: number): string {
    if (!Number.isFinite(lift) || lift === 0) return 'no change'
    const pct = (lift * 100).toFixed(1)
    return lift > 0 ? ui.theme.ok(`+${pct}% lift`) : ui.theme.bad(`${pct}%`)
  }

  private dominanceLine(dist: Record<string, number>): string {
    const entries = Object.entries(dist).sort((a, b) => b[1] - a[1])
    if (entries.length === 0) return 'n/a'
    return entries.map(([k, v]) => `${k} ${v}`).join(', ')
  }
}
