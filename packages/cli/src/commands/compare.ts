import { Args, Flags } from '@oclif/core'

import { BaseCommand } from '../base'
import {
  loadSuite,
  runSuite,
  formatSuiteText,
  type SuiteRunner,
} from '../lib/compare-suite'
import { interactive } from '../lib/tty'
import * as ui from '../lib/ui'

const num = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) ? v : Number(v) || 0)
const usd = (v: unknown): string => `$${num(v).toFixed(6)}`
const tokensOf = (m: any): number => num(m?.tokens_in) + num(m?.tokens_out)
const pad = (s: string, n: number): string => s.padEnd(n)

const QUALITY_PASS = new Set(['quality_held', 'quality_improved', 'passed_verification'])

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

const verdictLine = (dominance: string, quality: string, savingsPct: number, latencySaved: number): string => {
  const cheaper = savingsPct > 0
  const faster = latencySaved > 0
  const held = QUALITY_PASS.has(quality)
  if (dominance === 'dominant') return ui.theme.ok('Byte wins — cheaper, faster, quality held')
  if (dominance === 'regressed') return ui.theme.bad('Regressed — direct was the better choice here')
  if (cheaper || faster) {
    const wins = [cheaper ? `${savingsPct.toFixed(0)}% cheaper` : '', faster ? `${Math.abs(latencySaved)}ms faster` : ''].filter(Boolean).join(', ')
    return ui.theme.ok(`Byte wins — ${wins}`) + (held ? '' : ui.theme.muted(' · quality unverified'))
  }
  return ui.theme.muted('Neutral — no clear difference')
}

// --- statistics for multi-sample runs -------------------------------------------------

// Two-sided 95% Student-t critical values by degrees of freedom (n-1). Small-sample exact
// values; for df beyond the table we converge to the normal 1.96. Used to widen the CI
// honestly when only a handful of samples are taken.
const T95: Record<number, number> = {
  1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
  9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 25: 2.06, 30: 2.042, 40: 2.021, 60: 2.0, 120: 1.98,
}
export function tCritical95(df: number): number {
  if (df <= 0) return 0
  if (T95[df] !== undefined) return T95[df]
  const keys = Object.keys(T95).map(Number).sort((a, b) => a - b)
  for (const k of keys) if (df < k) return T95[k]
  return 1.96
}

export interface Interval {
  mean: number
  ci: number // half-width of the 95% confidence interval (mean ± ci)
  n: number
}

// Mean and 95% confidence half-width (t-interval) of a sample. With a single observation
// the CI is undefined, so ci is 0, and the single-sample path renders exactly as before.
export function tInterval(values: number[]): Interval {
  const n = values.length
  if (n === 0) return { mean: 0, ci: 0, n: 0 }
  const mean = values.reduce((s, v) => s + v, 0) / n
  if (n === 1) return { mean, ci: 0, n }
  const variance = values.reduce((s, v) => s + (v - mean) ** 2, 0) / (n - 1)
  const sd = Math.sqrt(variance)
  const se = sd / Math.sqrt(n)
  return { mean, ci: tCritical95(n - 1) * se, n }
}

export interface SampleMetrics {
  cost_usd: number
  latency_ms: number
  tokens_in: number
  tokens_out: number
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
    savings_usd: num(m?.savings_usd),
    savings_pct: num(m?.savings_pct),
    latency_saved_ms: num(m?.latency_saved_ms),
    accuracy_lift: num(m?.accuracy_lift),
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
      tokens: tInterval(col((s) => s.direct.tokens_in + s.direct.tokens_out)),
    },
    byte: {
      cost: tInterval(col((s) => s.byte.cost_usd)),
      latency: tInterval(col((s) => s.byte.latency_ms)),
      tokens: tInterval(col((s) => s.byte.tokens_in + s.byte.tokens_out)),
    },
    savingsUsd: tInterval(col((s) => s.byte.savings_usd)),
    savingsPct: tInterval(col((s) => s.byte.savings_pct)),
    latencySavedMs: tInterval(col((s) => s.byte.latency_saved_ms)),
    accuracyLift: tInterval(col((s) => s.byte.accuracy_lift)),
    winRate: n ? wins / n : 0,
    dominance,
  }
}

// One direct-vs-Byte SSE pass. Collects the per-lane metrics panels and returns the raw
// direct/byte metrics plus the compare_summary the gateway attaches to the byte panel.
export async function runCompareOnce(
  api: { compareStream(body: Record<string, unknown>): AsyncGenerator<any> },
  body: Record<string, unknown>,
): Promise<{ direct: any; byte: any; summary: any }> {
  const panels: Record<string, any> = {}
  for await (const event of api.compareStream(body)) {
    const panel = String(event?.panel || '')
    if (event?.metrics && (panel === 'direct' || panel === 'byte')) panels[panel] = event.metrics
  }
  const byte = panels.byte || {}
  return { direct: panels.direct || {}, byte, summary: byte.compare_summary || {} }
}

const ci = (i: Interval, fmt: (v: number) => string): string => (i.n > 1 ? `${fmt(i.mean)} ± ${fmt(i.ci)}` : fmt(i.mean))

export default class Compare extends BaseCommand {
  static description = 'Prove the win: run a prompt direct vs through Byte and compare cost, latency, and quality.'

  static examples = [
    '<%= config.bin %> compare "Summarize the latest release notes"',
    '<%= config.bin %> compare "Refactor this function" --model byte-2-deepseek-chat',
    '<%= config.bin %> compare "Explain this trace" --samples 5',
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
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(Compare)
    await this.requireToken(flags)
    const api = this.api(flags)
    const runner: SuiteRunner = (body) => runCompareOnce(api, body)

    if (flags.suite) return this.runSuite(flags, runner)

    if (!args.prompt) {
      this.error('Provide a prompt, or use --suite <file>.', { code: 'BYTE_USAGE', exit: 2 })
    }
    const body = { messages: [{ role: 'user', content: args.prompt }], model: flags.model }

    if (flags.samples > 1) return this.runSamples(flags, runner, body)
    return this.runSingle(flags, runner, body)
  }

  // Single-sample path. Output is byte-for-byte the same as before the multi-sample work.
  private async runSingle(flags: Record<string, any>, runner: SuiteRunner, body: Record<string, unknown>): Promise<unknown> {
    const spin = !this.jsonEnabled() && interactive() ? await ui.spinner() : null
    spin?.start('Running the prompt direct and through Byte…')
    let result: { direct: any; byte: any; summary: any }
    try {
      result = await runner(body)
    } finally {
      spin?.stop('Comparison complete')
    }
    const { direct, byte, summary } = result

    if (this.jsonEnabled()) return { direct, byte, summary }

    // Neither lane produced a metrics panel: same guidance as before the refactor.
    if (Object.keys(direct).length === 0 && Object.keys(byte).length === 0) {
      this.log('No comparison result was produced. Make sure a provider and model alias are configured (`bytevion setup`).')
      return { direct, byte, summary }
    }

    const savings = num(summary.savings_usd ?? byte.savings_usd)
    const savingsPct = num(byte.savings_pct)
    const latencySaved = num(summary.latency_saved_ms ?? byte.latency_saved_ms)
    const dominance = String(byte.dominance_status || summary.dominance_status || 'n/a')
    const quality = String(byte.quality_guard_state || 'not_measured')
    const accuracyLift = num(byte.accuracy_lift ?? summary.accuracy_lift)

    this.log('')
    this.log(`  ${pad('', 16)}${pad('Direct', 18)}Byte`)
    this.log(`  ${pad('Cost', 16)}${pad(usd(direct.cost_usd), 18)}${usd(byte.cost_usd)}`)
    this.log(`  ${pad('Latency (ms)', 16)}${pad(String(num(direct.latency_ms)), 18)}${num(byte.latency_ms)}`)
    this.log(`  ${pad('Tokens', 16)}${pad(String(tokensOf(direct)), 18)}${tokensOf(byte)}`)
    this.log('')
    const sign = latencySaved >= 0 ? '−' : '+'
    this.log(`  Savings    ${usd(savings)} (${savingsPct.toFixed(1)}%)`)
    this.log(`  Latency    ${sign}${Math.abs(latencySaved)} ms`)
    this.log(`  Accuracy   ${this.accuracyLabel(accuracyLift)}`)
    this.log(`  Quality    ${qualityLabel(quality)}`)
    this.log(`  Verdict    ${verdictLine(dominance, quality, savingsPct, latencySaved)}`)
    this.log('')

    return { direct, byte, summary }
  }

  // Multi-sample path. Runs the SSE compare N×, aggregates to mean ± 95% CI, and surfaces
  // win-rate, accuracy lift, and the dominance distribution.
  private async runSamples(flags: Record<string, any>, runner: SuiteRunner, body: Record<string, unknown>): Promise<unknown> {
    const n = flags.samples as number
    const spin = !this.jsonEnabled() && interactive() ? await ui.spinner() : null
    spin?.start(`Running the comparison ${n}×…`)
    const samples: Array<{ direct: SampleMetrics; byte: SampleMetrics }> = []
    try {
      for (let i = 0; i < n; i++) {
        spin?.message(`Sample ${i + 1}/${n}…`)
        const { direct, byte } = await runner(body)
        samples.push({ direct: toSample(direct), byte: toSample(byte) })
      }
    } finally {
      spin?.stop('Comparison complete')
    }

    const agg = aggregate(samples)
    if (this.jsonEnabled()) return { samples: agg.n, aggregate: agg }

    this.log('')
    this.log(`  ${n} samples · mean ± 95% CI`)
    this.log(`  ${pad('', 16)}${pad('Direct', 22)}Byte`)
    this.log(`  ${pad('Cost', 16)}${pad(ci(agg.direct.cost, usd), 22)}${ci(agg.byte.cost, usd)}`)
    this.log(`  ${pad('Latency (ms)', 16)}${pad(ci(agg.direct.latency, (v) => v.toFixed(0)), 22)}${ci(agg.byte.latency, (v) => v.toFixed(0))}`)
    this.log(`  ${pad('Tokens', 16)}${pad(ci(agg.direct.tokens, (v) => v.toFixed(0)), 22)}${ci(agg.byte.tokens, (v) => v.toFixed(0))}`)
    this.log('')
    this.log(`  Savings    ${ci(agg.savingsUsd, usd)} (${ci(agg.savingsPct, (v) => `${v.toFixed(1)}%`)})`)
    this.log(`  Latency    ${ci(agg.latencySavedMs, (v) => `${v >= 0 ? '−' : '+'}${Math.abs(Math.round(v))} ms`)} saved`)
    this.log(`  Accuracy   ${ci(agg.accuracyLift, (v) => this.accuracyLabel(v))}`)
    this.log(`  Win rate   ${(agg.winRate * 100).toFixed(0)}% (${Math.round(agg.winRate * n)}/${n})`)
    this.log(`  Dominance  ${this.dominanceLine(agg.dominance)}`)
    this.log('')

    return { samples: agg.n, aggregate: agg }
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

    if (this.jsonEnabled()) return report
    this.log(formatSuiteText(report))
    // CI-friendly exit: any regression flags the run as failed.
    if (report.regressed > 0) process.exitCode = 4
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
