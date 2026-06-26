import { Args, Flags } from '@oclif/core'

import { BaseCommand } from '../../base'
import { type AttestationEnvelope, unwrapJsonFloats } from '../../lib/attest'
import { fmtUsd, num, renderTable } from '../../lib/output'
import { interactive } from '../../lib/tty'
import * as ui from '../../lib/ui'

// `bytevion run-diff <bundle-id> --to-model <alias> | --to-preset <preset>` - a COUNTERFACTUAL
// replay of a recorded run bundle under a different model/preset, with the recorded tool RESULTS
// pinned so the agent's trajectory is held fixed and ONLY the model/route varies. This is the
// primitive `compare` cannot do: compare runs a single prompt twice; run-diff holds a whole
// multi-turn trajectory fixed and diffs it. The quality signal is the tool-call-SEQUENCE
// divergence (did the alternative model call the same tools in the same order?) plus an output
// similarity, never a fabricated accuracy number.
//
// HONESTY is the whole point of the rendering:
//   - the cost/latency deltas carry their N-sample 95% CIs, and the note states it plainly:
//     "counterfactual replay with pinned tool results; N-sample CIs, never byte-exact".
//   - the dominance verdict is the production never-worse oracle's word, not a p-value.
//   - the replay re-executes through the real path with the SAME tool environment pinned; it is
//     Bytevion's own measurement, never byte-exact and never provider-countersigned.
//
// As with `prove` / `plan` / `runs`, the rendering is a set of PURE, exported functions over the
// run-diff PAYLOAD the BACKEND signs, so the whole report tests with NO server (see
// run-diff.test.ts); the command only wires the api client to feed it. --json returns the raw
// signed envelope so machine consumers can verify the artifact offline.

// The exact honesty note the BACKEND emits and the CLI prints verbatim. Pinned as a constant so a
// test asserts the contract string never drifts (any change to the backend wording fails here).
export const RUN_DIFF_NOTE = 'counterfactual replay with pinned tool results; N-sample CIs, never byte-exact'

// Upper bound on --samples (BV-031). Mirrors the backend cap (10): each sample re-executes the
// WHOLE recorded trajectory through the real provider path, so it spends real tokens.
export const MAX_RUN_DIFF_SAMPLES = 10

// --- run-diff response types (the backend is authoritative; the CLI renders, it does not compute) ---

// One side of the diff (the recorded `from` model, or the counterfactual `to` model): the model
// id and its total cost / latency over the (replayed) trajectory.
export interface RunDiffSide {
  model?: string
  preset?: string
  total_cost_usd?: number
  total_latency_ms?: number
}

// A 95% confidence interval as a [lo, hi] pair, in the same units as the statistic (here, percent).
// A wide interval is exactly what an honest reader needs, so it is always rendered next to the
// point estimate.
export type Ci95 = [number, number]

// The CI block. Only the cost-delta CI is part of the contract today; the shape is left open so a
// latency-delta CI can be added without a breaking change.
export interface RunDiffCi {
  cost_delta_pct_ci95?: Ci95
}

// One per-turn row of the diff: the turn index, the model each side used on that turn, and the
// per-turn cost / latency delta (counterfactual minus recorded). `tool_calls_match` says whether
// the alternative model made the same tool-call sequence on this turn (the per-turn slice of the
// trajectory-divergence signal).
export interface RunDiffTurn {
  turn_index: number
  from_alias?: string
  to_alias?: string
  cost_delta_usd?: number
  latency_delta_ms?: number
  tool_calls_match?: boolean
}

// The full run-diff RESPONSE the backend emits. `tool_sequence_divergence` is 0 when the
// counterfactual model called the SAME tools in the SAME order across the whole trajectory (a
// higher number = it diverged). `output_similarity` is 0..1. `dominance_status` is the never-worse
// oracle's verdict for the `to` side vs the recorded `from` side.
export interface RunDiffResponse {
  bundle_id: string
  from: RunDiffSide
  to: RunDiffSide
  to_preset?: string
  toPreset?: string
  cost_delta_pct?: number
  latency_delta_pct?: number
  tool_sequence_divergence?: number
  output_similarity?: number
  samples?: number
  ci?: RunDiffCi
  dominance_status?: string
  note?: string
  turns?: RunDiffTurn[]
}

export interface RunDiffNormalizeOptions {
  toModel?: string
  toPreset?: string
}

function asRecord(value: unknown): Record<string, unknown> | undefined {
  return value && typeof value === 'object' && !Array.isArray(value) ? (value as Record<string, unknown>) : undefined
}

function nonEmptyString(value: unknown): string | undefined {
  return typeof value === 'string' && value.trim() ? value.trim() : undefined
}

function isSignedEnvelope(value: unknown): value is AttestationEnvelope {
  const o = asRecord(value)
  return Boolean(
    o &&
      asRecord(o.payload) &&
      typeof o.schema_version === 'string' &&
      typeof o.payload_sha256 === 'string' &&
      typeof o.signature === 'string',
  )
}

function runDiffPreset(res: RunDiffResponse): string | undefined {
  return nonEmptyString(res.to_preset) ?? nonEmptyString(res.toPreset) ?? nonEmptyString((res.to as any)?.preset)
}

// The backend returns a signed byte.run_diff.v1 envelope. Human output renders the payload, while
// --json preserves the outer attestation wrapper.
export function unwrapRunDiffPayload(raw: unknown): RunDiffResponse {
  const payload = isSignedEnvelope(raw) ? raw.payload : raw
  return (unwrapJsonFloats(payload ?? {}) ?? {}) as RunDiffResponse
}

// Fill in request-only target context for display when talking to older servers that omitted it.
// New servers sign this context into the payload; --json returns the raw envelope unchanged.
export function normalizeRunDiffPayload(raw: unknown, opts: RunDiffNormalizeOptions = {}): RunDiffResponse {
  const payload = unwrapRunDiffPayload(raw)
  const to = { ...(asRecord(payload.to) ?? {}) } as RunDiffSide
  const toModel = nonEmptyString(to.model) ?? nonEmptyString(opts.toModel)
  const toPreset = runDiffPreset(payload) ?? nonEmptyString(opts.toPreset)
  if (toModel) to.model = toModel
  if (toPreset) to.preset = toPreset
  return {
    ...payload,
    to,
    ...(toPreset ? { to_preset: toPreset } : {}),
  }
}

export function runDiffTargetLabel(res: RunDiffResponse): string {
  const toModel = nonEmptyString(res.to?.model)
  const toPreset = runDiffPreset(res)
  if (toModel && toPreset) return `${toModel} (preset ${toPreset})`
  if (toPreset) return `preset ${toPreset}`
  return toModel ?? '-'
}

// Like proof output, run-diff JSON is a signed artifact. Prefer the raw HTTP body so JSON number
// lexemes stay byte-for-byte verifiable by the attestation hash.
export function runDiffJsonEnvelopeText(raw: unknown, rawText?: string): string {
  const text = String(rawText || '').trim()
  return text || JSON.stringify(raw, null, 2)
}

// --- coercion / formatting helpers (defensive: a sparse response must render cleanly, never NaN) ---

// A delta percent with an explicit sign, where NEGATIVE = the counterfactual model was CHEAPER /
// FASTER (cost/latency went DOWN) and POSITIVE = it was more expensive / slower. Zero is a neutral
// "0%". We never invent a sign convention beyond the value the backend computed.
export function fmtDeltaPct(value: unknown): string {
  const n = num(value)
  if (n === 0) return '0%'
  const body = `${Math.abs(n).toFixed(1)}%`
  return n > 0 ? `+${body}` : `-${body}`
}

// A signed dollar delta (counterfactual minus recorded) with an explicit +/- so a per-turn row
// that ADDED cost reads differently from one that saved it. Zero renders as a neutral "0".
export function signedUsd(value: unknown): string {
  const n = num(value)
  if (n === 0) return '0'
  const body = fmtUsd(Math.abs(n))
  return n > 0 ? `+${body}` : `-${body}`
}

// A signed integer delta (ms) with a leading +/- and thousands grouping.
export function signedMs(value: unknown): string {
  const n = Math.round(num(value))
  if (n === 0) return '0ms'
  const body = Math.abs(n).toLocaleString('en-US')
  return `${n > 0 ? '+' : '-'}${body}ms`
}

// Render a [lo, hi] 95% CI as "[lo%, hi%]". A missing/garbage bound folds to a dash inside the
// bracket so a malformed CI is visibly incomplete rather than rendered as a confident "[0, 0]".
export function fmtCi95(ci: unknown): string {
  if (!Array.isArray(ci) || ci.length < 2) return '[-, -]'
  const fmt = (v: unknown): string => (typeof v === 'number' && Number.isFinite(v) ? `${v.toFixed(1)}%` : '-')
  return `[${fmt(ci[0])}, ${fmt(ci[1])}]`
}

// The tool-call-sequence divergence as an honest phrase. 0 = identical order + names ("identical");
// any positive value names the count of diverging turns. This is the trajectory quality signal, so
// it is described, never scored as a probability.
export function divergenceLabel(value: unknown): string {
  const n = num(value)
  if (n <= 0) return 'identical (same tools, same order)'
  const turns = Math.round(n)
  return `${turns} turn(s) diverged`
}

// Output similarity in 0..1 rendered as a percent. A missing value folds to a dash so it is never
// shown as a confident 0%.
export function similarityLabel(value: unknown): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '-'
  const scaled = value <= 1 ? value * 100 : value
  return `${scaled.toFixed(1)}%`
}

// A short, friendly word for the dominance verdict of the counterfactual `to` side vs the recorded
// `from` side. Matches the wording used across `prove` so the vocabulary is consistent; an unknown
// verdict passes through rather than being invented, and a p-value is never implied.
//
// BV-029: ONLY the winning token "dominant" maps to "never-worse". The backend's verdict set is
// dominant | partial | neutral | regressed; the antonym "dominated" (and any other/unknown token)
// passes through verbatim, so a losing verdict is never collapsed into the positive one.
export function dominanceWord(status: unknown): string {
  switch (String(status ?? '').toLowerCase()) {
    case 'dominant':
      return 'never-worse'
    case 'neutral':
      return 'neutral'
    case 'regressed':
      return 'regressed'
    default:
      return String(status || 'n/a')
  }
}

// The headline view: the from/to models, the cost/latency deltas WITH the cost-delta 95% CI, the
// sample count behind them, the trajectory-divergence + output-similarity quality signals, and the
// dominance verdict. Returned as display strings so the command lays them out and a test asserts
// the numbers directly. Always carries `samples` so a delta is never shown without its sample size.
export interface RunDiffHeadlineView {
  bundleId: string
  fromModel: string
  toModel: string
  fromCost: string
  toCost: string
  fromLatency: string
  toLatency: string
  costDelta: string
  costDeltaCi: string
  latencyDelta: string
  samples: number
  divergence: string
  similarity: string
  dominance: string
  note: string
}

export function runDiffHeadlineView(res: RunDiffResponse): RunDiffHeadlineView {
  const from = res.from ?? ({} as RunDiffSide)
  const to = res.to ?? ({} as RunDiffSide)
  const ci = res.ci ?? ({} as RunDiffCi)
  return {
    bundleId: String(res.bundle_id ?? '-'),
    fromModel: String(from.model ?? '-'),
    toModel: runDiffTargetLabel(res),
    fromCost: fmtUsd(num(from.total_cost_usd)),
    toCost: fmtUsd(num(to.total_cost_usd)),
    fromLatency: `${Math.round(num(from.total_latency_ms)).toLocaleString('en-US')}ms`,
    toLatency: `${Math.round(num(to.total_latency_ms)).toLocaleString('en-US')}ms`,
    costDelta: fmtDeltaPct(res.cost_delta_pct),
    costDeltaCi: fmtCi95(ci.cost_delta_pct_ci95),
    latencyDelta: fmtDeltaPct(res.latency_delta_pct),
    samples: Math.max(1, Math.round(num(res.samples))),
    divergence: divergenceLabel(res.tool_sequence_divergence),
    similarity: similarityLabel(res.output_similarity),
    dominance: dominanceWord(res.dominance_status),
    note: typeof res.note === 'string' && res.note ? res.note : RUN_DIFF_NOTE,
  }
}

// The per-turn diff table: one row per turn with the model each side used, the per-turn cost and
// latency delta (counterfactual minus recorded), and whether the tool-call sequence matched on that
// turn. renderTable falls back to TSV when piped.
export function renderTurnDiffTable(turns: RunDiffTurn[]): string {
  const rows = turns.map((t) => [
    String(num(t.turn_index)),
    String(t.from_alias ?? '-'),
    String(t.to_alias ?? '-'),
    signedUsd(t.cost_delta_usd),
    signedMs(t.latency_delta_ms),
    t.tool_calls_match === false ? 'diverged' : 'same',
  ])
  return renderTable(['Turn', 'From', 'To', 'Cost ', 'Latency ', 'Tools'], rows)
}

export default class RunDiff extends BaseCommand {
  static description =
    'Counterfactually replay a recorded run bundle under a different model or preset, with the recorded tool results PINNED so the trajectory is held fixed and only the model/route varies. Renders the total cost/latency delta with N-sample 95% CIs, the per-turn breakdown, the tool-call-sequence divergence (0 = identical), the output similarity, and the never-worse dominance verdict. This is the trajectory-level diff `compare` cannot do.'

  static examples = [
    '<%= config.bin %> run-diff 7f3a2b9c --to-model byte-2-deepseek-chat',
    '<%= config.bin %> run-diff 7f3a2b9c --to-preset balanced --samples 5',
    '<%= config.bin %> run-diff 7f3a2b9c --to-model gpt-4o --json',
  ]

  static args = {
    'bundle-id': Args.string({ description: 'Run bundle id to replay (from `bytevion runs`)', required: true }),
  }

  static flags = {
    'to-model': Flags.string({
      description: 'Replay the bundle under this model (byte alias). Mutually exclusive with --to-preset.',
      exclusive: ['to-preset'],
    }),
    'to-preset': Flags.string({
      description: 'Replay the bundle under this optimization preset. Mutually exclusive with --to-model.',
      exclusive: ['to-model'],
    }),
    samples: Flags.integer({
      description: `Repeat the replay N times and report the deltas as mean ± 95% CI (more samples tighten the CIs). 1-${MAX_RUN_DIFF_SAMPLES}.`,
      min: 1,
      max: MAX_RUN_DIFF_SAMPLES,
    }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(RunDiff)
    await this.requireToken(flags)

    const toModel = flags['to-model'] as string | undefined
    const toPreset = flags['to-preset'] as string | undefined
    // Exactly one target is required: with neither there is nothing to diff against, so fail fast
    // with a precise usage error (no provider tokens spent) instead of an opaque server 4xx.
    if (!toModel && !toPreset) {
      this.error('Provide --to-model <alias> or --to-preset <preset> to replay the bundle against.', {
        code: 'BYTE_USAGE',
        exit: 2,
      })
    }

    const spin = !this.jsonEnabled() && interactive() ? await ui.spinner() : null
    spin?.start('Replaying the recorded run with the tool results pinned (this spends provider tokens)…')
    let raw: unknown
    let rawText = ''
    try {
      raw = await this.api(flags).runDiff({
        bundleId: args['bundle-id'],
        toModel,
        toPreset,
        samples: flags.samples,
      }, (text) => { rawText = text })
    } finally {
      spin?.stop('Replay complete')
    }

    // --json returns the raw signed envelope for a machine consumer / redirect.
    if (this.jsonEnabled()) {
      this.log(runDiffJsonEnvelopeText(raw, rawText))
      return undefined
    }

    const res = normalizeRunDiffPayload(raw, { toModel, toPreset })

    this.renderDiff(res)
    return res
  }

  // The full run-diff view: the from/to header, the cost/latency deltas WITH the cost-delta CI and
  // the sample size, the per-turn table, the trajectory-divergence + output-similarity quality
  // signals, the dominance verdict, and the verbatim honesty note. The honesty guardrails are
  // stated in-line (N-sample CIs, never byte-exact, tool environment pinned).
  private renderDiff(res: RunDiffResponse): void {
    const v = runDiffHeadlineView(res)

    this.log('')
    this.log(`  ${ui.theme.bold('Run diff')}   bundle ${ui.theme.accent(v.bundleId)} · ${v.samples} sample(s)`)
    this.log(`  ${ui.theme.muted(`from ${v.fromModel}  →  to ${v.toModel}`)}`)
    this.log('')

    // From-vs-to totals, then the deltas, each printed WITH its CI / sample size where one exists,
    // so a number is never shown without the uncertainty around it.
    this.log(`  ${''.padEnd(14)}${'From'.padEnd(18)}To`)
    this.log(`  ${'Cost'.padEnd(14)}${v.fromCost.padEnd(18)}${v.toCost}`)
    this.log(`  ${'Latency'.padEnd(14)}${v.fromLatency.padEnd(18)}${v.toLatency}`)
    this.log('')
    this.log(`  ${'Delta'.padEnd(14)}${'Estimate'.padEnd(14)}95% CI`)
    this.log(`  ${'Cost'.padEnd(14)}${v.costDelta.padEnd(14)}${v.costDeltaCi}`)
    this.log(`  ${'Latency'.padEnd(14)}${v.latencyDelta.padEnd(14)}${ui.theme.muted('(point estimate)')}`)
    this.log('')

    // Per-turn evidence so the headline deltas are read in the context of the trajectory.
    const turns = Array.isArray(res.turns) ? res.turns : []
    if (turns.length) {
      this.log(`  ${ui.theme.bold('Per-turn')} (counterfactual minus recorded; Tools = did the sequence match this turn)`)
      this.log(renderTurnDiffTable(turns))
      this.log('')
    }

    // The trajectory quality signals: the tool-call-sequence divergence (0 = identical) and the
    // output similarity. These are the signal `compare` cannot produce (it cannot hold a multi-turn
    // trajectory fixed), and they are described honestly, never scored as a probability of correctness.
    this.log(`  Tool sequence  ${v.divergence}`)
    this.log(`  Output sim.    ${v.similarity}`)
    this.log(`  Dominance      ${this.dominanceColored(v.dominance)}`)
    this.log('')

    // The verbatim honesty note: a counterfactual replay with the tool environment pinned, N-sample
    // CIs, never byte-exact. Printed exactly as the backend emits it (and pinned in a test).
    this.log(`  ${ui.theme.muted(v.note)}`)
    this.log('')
  }

  // Colour the dominance word: a never-worse verdict is reassuring, a regression is loud, anything
  // else is neutral. The word itself is the honest oracle verdict from runDiffHeadlineView.
  private dominanceColored(word: string): string {
    if (word === 'never-worse') return ui.theme.ok(word)
    if (word === 'regressed') return ui.theme.bad(word)
    return ui.theme.muted(word)
  }
}
