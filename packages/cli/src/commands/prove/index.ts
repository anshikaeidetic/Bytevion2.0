import { readFileSync, writeFileSync } from 'node:fs'

import { Flags } from '@oclif/core'

import { BaseCommand } from '../../base'
import { type AttestationEnvelope } from '../../lib/attest'
import { ByteError } from '../../lib/errors'
import { fmtUsd, num, pctFromRatio, renderTable } from '../../lib/output'
import { interactive } from '../../lib/tty'
import * as ui from '../../lib/ui'

// `bytevion prove` - sign a cost+quality proof on the user's OWN tasks. It runs each task
// through Bytevion's real production dual-lane path (a direct call vs the optimized Byte call,
// the SAME execute_chat + the SAME verifier production uses) `samples` times, then renders the
// proof the BACKEND emits: per-task and overall cost/latency reduction, the measured quality
// STATES, the dominance pass-rate, the never-worse count, n, and the 95% confidence intervals.
//
// HONESTY is the whole point of this command:
//   - quality is the verifier's VERDICT only (held | review | unverified) - never a number or
//     a p-value. A "held" task is one the verifier confirmed Byte's answer held up vs direct.
//   - n and the 95% CIs are ALWAYS shown, so a reader sees the sample size behind any number.
//   - the server REFUSES to claim a win below the sample floor or when a CI is too wide; when
//     `passed` is false the CLI prints the refusal_reason verbatim and exits nonzero, so a weak
//     proof can never be mistaken for a strong one (and a CI gate fails on it).
//
// The numbers are Bytevion's own measurements over the user's own tasks; they are never
// byte-exact and never provider-countersigned. The proof arrives as a byte_attest envelope (the
// K1 keystone) so it can be written with --out and verified OFFLINE later via `prove verify`.
//
// As with `plan`, the rendering is a set of PURE, exported functions over the PROOF payload the
// backend emits, so the whole report tests with NO server (see prove.test.ts); the command only
// wires the api client to feed them. --json returns the raw signed envelope untouched.

// --- PROOF payload types (the backend is authoritative; the CLI renders, it does not compute) ---

// The REAL verifier verdict for a task. These are the ONLY quality values that may appear; a
// number / score / p-value is never a quality_state. "held" = the verifier confirmed Byte's
// answer held vs direct; "review" = it flagged the pair for a human; "unverified" = it could
// not reach a verdict (e.g. no verifier signal for this task class).
export type QualityState = 'held' | 'review' | 'unverified' | string

// One side of a task's measurement: the cost in USD, the latency in ms, and the verifier STATE
// for that side. `direct` is the unoptimized provider call; `byte` is the optimized Byte call.
export interface ProofSide {
  cost_usd: number
  latency_ms: number
  quality_state: QualityState
}

// One proved task. `prompt_hash` identifies the task without revealing the prompt (the proof is
// shareable). `dominance_status` is the never-worse oracle's verdict for THIS task's Byte side
// vs its direct side (dominated/neutral = never-worse; regressed = a loss).
export interface ProofTask {
  prompt_hash: string
  direct: ProofSide
  byte: ProofSide
  dominance_status: string
}

// A 95% confidence interval as a [lo, hi] pair, in the same units as the statistic (here,
// percent). A wide interval is exactly what makes the server refuse a win, so we always show it.
export type Ci95 = [number, number]

// The aggregate over measured tasks. Replicates are averaged into one observation per task.
export interface ProofAggregate {
  // Overall cost / latency reduction as a PERCENT (positive = Byte is cheaper / faster).
  cost_reduction_pct: number
  latency_reduction_pct: number
  // How many task observations were never-worse vs direct (the count the backend reports).
  never_worse_count: number
  // The fraction in [0,1] of observations the dominance oracle rated "dominant" (rendered ×100).
  dominance_pass_rate: number
  // How many task observations the verifier rated "held" (quality preserved vs direct).
  quality_held_count: number
}

// The 95% CIs on the headline reductions. Always rendered next to the point estimates.
export interface ProofCi {
  cost_reduction_pct_ci95: Ci95
  latency_reduction_pct_ci95: Ci95
}

// The full PROOF document the backend signs (it is the `payload` of the byte_attest envelope).
export interface ProofPayload {
  schema_version: string
  generated_at: string
  // Where the tasks came from: a user-supplied suite file, or recorded history.
  suite_source: 'suite' | 'history' | string
  // Total number of task observations behind the aggregate (one averaged observation per task).
  n: number
  samples_per_task: number
  tasks: ProofTask[]
  aggregate: ProofAggregate
  ci: ProofCi
  // The server's honest verdict: false when n is below the floor or a CI is too wide.
  passed: boolean
  // A human reason present (and printed) whenever passed is false; '' / absent on a pass.
  refusal_reason?: string
}

// --- coercion / formatting helpers (defensive: a sparse payload must render cleanly, never NaN) ---

// A reduction percent with an explicit sign so a NEGATIVE reduction (Byte was more expensive /
// slower on this slice) reads as a loss, not a silent win. Neutral "0%" for zero. We never
// invent a sign convention beyond the value the backend computed.
export function fmtReductionPct(value: unknown): string {
  const n = num(value)
  if (n === 0) return '0%'
  const body = `${Math.abs(n).toFixed(1)}%`
  return n > 0 ? `+${body}` : `-${body}`
}

// Render a [lo, hi] 95% CI as "[lo%, hi%]". A missing/garbage bound folds to a dash inside the
// bracket so a malformed CI is visibly incomplete rather than rendered as a confident "[0, 0]".
export function fmtCi95(ci: unknown): string {
  if (!Array.isArray(ci) || ci.length < 2) return '[-, -]'
  const lo = ci[0]
  const hi = ci[1]
  const fmt = (v: unknown): string => (typeof v === 'number' && Number.isFinite(v) ? `${v.toFixed(1)}%` : '-')
  return `[${fmt(lo)}, ${fmt(hi)}]`
}

// A short, friendly word for a per-task dominance verdict. A proof only ever CLAIMS a win when
// the server says so; these words describe each task honestly relative to its direct baseline.
//
// BV-029: ONLY the winning token "dominant" maps to "never-worse". The backend's authoritative
// verdict set (byte_utils.compute) is dominant | partial | neutral | regressed; there is no
// "dominated", and the old code that mapped that antonym to the POSITIVE verdict could silently
// flip a loss into a win. Every other token (neutral, partial, regressed, and any unknown/future
// value such as "dominated") passes through verbatim so a losing or unrecognized verdict is never
// dressed up as never-worse.
export function dominanceWord(status: string): string {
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

// The plan/proof signature head line: the attestation that binds this exact proof, identified
// by its key fingerprint + payload-hash head + schema. The full signature is NEVER printed.
// Reads the identifying fields off the signed envelope (not the payload).
export function signatureLine(envelope: Pick<AttestationEnvelope, 'schema_version' | 'payload_sha256' | 'key_fingerprint'> | undefined): string {
  const s = envelope ?? ({} as Partial<AttestationEnvelope>)
  const fp = typeof s.key_fingerprint === 'string' && s.key_fingerprint ? s.key_fingerprint : 'unsigned'
  const hashHead =
    typeof s.payload_sha256 === 'string' && s.payload_sha256 ? `${s.payload_sha256.slice(0, 16)}…` : '-'
  const schema = typeof s.schema_version === 'string' && s.schema_version ? s.schema_version : '-'
  return `key ${fp} · payload ${hashHead} · ${schema}`
}

// --- pure renderers: each returns the lines/string to print, so they test without a server ---

// The per-task table: one row per proved task with its prompt hash, the direct-vs-byte cost and
// latency, the verifier STATE on each side, and the dominance verdict for that task. Quality is
// shown as the state word only (held/review/unverified), never a number.
export function renderTasksTable(payload: ProofPayload): string {
  const tasks = Array.isArray(payload.tasks) ? payload.tasks : []
  const rows = tasks.map((t) => {
    const direct = t.direct ?? ({} as ProofSide)
    const byte = t.byte ?? ({} as ProofSide)
    return [
      String(t.prompt_hash ?? '-').slice(0, 16),
      fmtUsd(num(direct.cost_usd)),
      fmtUsd(num(byte.cost_usd)),
      `${Math.round(num(direct.latency_ms)).toLocaleString('en-US')}ms`,
      `${Math.round(num(byte.latency_ms)).toLocaleString('en-US')}ms`,
      String(byte.quality_state ?? '-'),
      dominanceWord(String(t.dominance_status ?? '')),
    ]
  })
  return renderTable(
    ['Task', 'Direct $', 'Byte $', 'Direct ms', 'Byte ms', 'Quality', 'Dominance'],
    rows,
  )
}

// The headline reductions with their 95% CIs, as display strings (not lines) so the command can
// lay them out and a test can assert the numbers directly. n + samples_per_task are carried so
// the caller can always print the sample size beside the claim.
export interface ProofHeadlineView {
  n: number
  samplesPerTask: number
  suiteSource: string
  costReduction: string
  costReductionCi: string
  latencyReduction: string
  latencyReductionCi: string
  neverWorseCount: number
  dominancePassRate: string
  qualityHeldCount: number
  passed: boolean
}

export function proofHeadlineView(payload: ProofPayload): ProofHeadlineView {
  const agg = payload.aggregate ?? ({} as ProofAggregate)
  const ci = payload.ci ?? ({} as ProofCi)
  return {
    n: Math.round(num(payload.n)),
    samplesPerTask: Math.round(num(payload.samples_per_task)),
    suiteSource: String(payload.suite_source ?? '-'),
    costReduction: fmtReductionPct(agg.cost_reduction_pct),
    costReductionCi: fmtCi95(ci.cost_reduction_pct_ci95),
    latencyReduction: fmtReductionPct(agg.latency_reduction_pct),
    latencyReductionCi: fmtCi95(ci.latency_reduction_pct_ci95),
    neverWorseCount: Math.round(num(agg.never_worse_count)),
    // BV-046: dominance_pass_rate is a 0..1 FRACTION (dominant count / n), so it always scales
    // ×100 via the explicit ratio formatter, with no ambiguous n<=1 guess.
    dominancePassRate: pctFromRatio(agg.dominance_pass_rate),
    qualityHeldCount: Math.round(num(agg.quality_held_count)),
    passed: payload.passed === true,
  }
}

// The honest one-line verdict word for the proof as a whole, derived ONLY from `passed`. On a
// refusal it is the literal word "refused" - never a softened "inconclusive" that could read as
// a near-win. The refusal_reason is printed separately, verbatim from the server.
export function verdictWord(payload: Pick<ProofPayload, 'passed'>): string {
  return payload.passed === true ? 'proven' : 'refused'
}

// The refusal reason to print when a proof did not pass. Falls back to a precise default when
// the server omitted one, so a failed proof always says WHY (commonly: too few samples).
export function refusalReason(payload: Pick<ProofPayload, 'passed' | 'refusal_reason'>): string {
  if (payload.passed === true) return ''
  const r = typeof payload.refusal_reason === 'string' ? payload.refusal_reason.trim() : ''
  return r || 'not enough samples to claim a win'
}

// --json must still emit the signed proof envelope when the server signed a refusal. The nonzero
// exit code is carried separately so CI can gate on it while stdout remains the verifiable artifact.
export function proofJsonEnvelopeResult(envelope: AttestationEnvelope): AttestationEnvelope {
  const payload = (envelope?.payload ?? {}) as ProofPayload
  if (payload.passed !== true) process.exitCode = 1
  return envelope
}

// JSON proof output is itself a signed artifact, so when the HTTP client captured the raw server
// body we must print that text directly. Re-serializing the parsed envelope can change JSON float
// lexemes (for example 9e-05 -> 0.00009), which breaks the attestation payload hash.
export function proofJsonEnvelopeText(envelope: AttestationEnvelope, raw?: string): string {
  proofJsonEnvelopeResult(envelope)
  const text = String(raw || '').trim()
  return text || JSON.stringify(envelope, null, 2)
}

export default class Prove extends BaseCommand {
  static description =
    'Sign a cost+quality proof on YOUR OWN tasks: run each task through the real production dual-lane path (direct vs the optimized Byte call) and print the per-task and overall cost/latency reduction, the verifier quality states, the dominance pass-rate, the never-worse count, n, and the 95% CIs. Synchronous suites are capped at 25 tasks; --samples runs replicates per task and averages them into one observation per task. Refuses (and exits nonzero) when n is below the floor or a CI is too wide - a weak win is never claimed. The proof is a signed envelope you can write with --out and verify offline with `prove verify`.'

  static examples = [
    '<%= config.bin %> prove --suite ./tasks.json',
    '<%= config.bin %> prove --suite ./tasks.json --samples 3 --out proof.json',
    '<%= config.bin %> prove --from-history 20 --samples 3',
    '<%= config.bin %> prove --suite ./tasks.json --json > proof.json',
  ]

  static flags = {
    suite: Flags.string({
      description: 'Path to a JSON file of YOUR tasks to prove on (an array of prompts, or {prompts:[...]} / {tasks:[...]}). Mutually exclusive with --from-history.',
      exclusive: ['from-history'],
    }),
    'from-history': Flags.integer({
      description: 'Prove on the last N recorded chat prompts from your session history (web chat or agent sessions) instead of a suite file. Gateway API calls are not retained as replayable prompts; use --suite for those. Mutually exclusive with --suite.',
      exclusive: ['suite'],
    }),
    samples: Flags.integer({
      description: 'Repetitions per task, accepted range 1..3. Replicates are averaged into one observation per task, so proof n remains the measured task count.',
    }),
    out: Flags.string({
      char: 'o',
      description: 'Write the signed proof envelope to this file (then verify it offline with `bytevion prove verify <file>`)',
    }),
  }

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Prove)
    await this.requireToken(flags)

    const suitePath = flags.suite as string | undefined
    const fromHistory = flags['from-history'] as number | undefined
    if (!suitePath && fromHistory === undefined) {
      this.error('Provide --suite <file> or --from-history <n>.', { code: 'BYTE_USAGE', exit: 2 })
    }

    // Load + validate the suite locally so a typo'd path or a malformed file fails fast with a
    // precise message BEFORE any provider tokens are spent, never as an opaque server error.
    const suite = suitePath !== undefined ? this.loadSuite(suitePath) : undefined

    const spin = !this.jsonEnabled() && interactive() ? await ui.spinner() : null
    spin?.start('Running the proof (real dual-lane execution, this spends provider tokens)…')
    let envelope: AttestationEnvelope
    let rawProof = ''
    try {
      envelope = (await this.api(flags).prove({
        suite,
        fromHistory,
        samples: flags.samples,
      }, (t) => { rawProof = t })) as AttestationEnvelope
    } finally {
      spin?.stop('Proof complete')
    }

    // --out writes the raw signed envelope (every byte the offline verifier needs), regardless
    // of --json, so a user can both read the report AND keep the artifact in one run.
    if (flags.out) this.writeProof(flags.out, envelope, rawProof)

    // --json returns the raw signed envelope untouched for a machine consumer / redirect. On a
    // refusal we STILL emit/return the envelope (so the artifact round-trips) while setting a
    // nonzero exit code so a CI gate fails on a weak proof.
    const payload = (envelope?.payload ?? {}) as ProofPayload
    if (this.jsonEnabled()) {
      this.log(proofJsonEnvelopeText(envelope, rawProof))
      return undefined
    }

    this.renderProof(payload, envelope)

    // A refusal exits nonzero so `prove` is a usable gate: a weak win never returns success.
    if (payload.passed !== true) {
      return this.exit(1)
    }
    return envelope
  }

  // The full proof view: the per-task table, the headline reductions WITH their CIs and n, the
  // dominance/quality counts, the honesty caveat, the signature head, and - on a refusal - the
  // verbatim refusal reason. The honesty guardrails are stated in-line.
  private renderProof(payload: ProofPayload, envelope: AttestationEnvelope): void {
    const v = proofHeadlineView(payload)
    const verdict = verdictWord(payload)

    this.log('')
    const verdictColored =
      payload.passed === true ? ui.theme.ok(`proof ${verdict}`) : ui.theme.bad(`proof ${verdict}`)
    this.log(`  ${ui.theme.bold(verdictColored)}   source ${v.suiteSource} · n ${v.n} · ${v.samplesPerTask} sample(s)/task`)
    this.log('')

    // Per-task evidence first, so the headline is read in the context of the tasks behind it.
    this.log(`  ${ui.theme.bold('Per-task')} (direct vs Byte; quality is the verifier verdict, not a score)`)
    this.log(renderTasksTable(payload))
    this.log('')

    // The headline reductions, each printed WITH its 95% CI and the sample size, so a number is
    // never shown without the uncertainty around it.
    this.log(`  ${'Reduction'.padEnd(14)}${'Estimate'.padEnd(14)}95% CI`)
    this.log(`  ${'Cost'.padEnd(14)}${v.costReduction.padEnd(14)}${v.costReductionCi}`)
    this.log(`  ${'Latency'.padEnd(14)}${v.latencyReduction.padEnd(14)}${v.latencyReductionCi}`)
    this.log('')
    this.log(`  Never-worse    ${v.neverWorseCount}/${v.n} observations (dominance pass-rate ${v.dominancePassRate})`)
    this.log(`  Quality held   ${v.qualityHeldCount}/${v.n} (verifier verdict: held)`)
    this.log(`  Signature      ${ui.theme.muted(signatureLine(envelope))}`)
    this.log('')

    if (payload.passed === true) {
      this.log(
        `  ${ui.theme.muted('Measured over your own tasks via the production verifier. Bytevion\'s own measurements with N-sample CIs, not byte-exact or provider-countersigned. Quality is the verifier\'s verdict, never a p-value.')}`,
      )
    } else {
      // The refusal is loud and verbatim: a weak proof must say exactly why it is not a win.
      this.log(`  ${ui.theme.bad(`Refused: ${refusalReason(payload)}`)}`)
      this.log(
        `  ${ui.theme.muted('No win is claimed below the sample floor or when a CI is too wide. Add --samples or more tasks and re-run.')}`,
      )
    }
    this.log('')
  }

  // Load the suite file and normalize it to the shape the server expects. Accepts a bare JSON
  // array of prompts, or an object with a `prompts`/`tasks` array, so a user can hand us the
  // most natural file. A missing file, non-JSON content, or an unrecognizable shape is a clean
  // exit-2 usage error (no tokens spent), never an unhandled throw or an opaque server 4xx.
  private loadSuite(file: string): unknown {
    let raw: string
    try {
      raw = readFileSync(file, 'utf8')
    } catch {
      throw new ByteError(`Cannot read suite file: ${file}`, 'BYTE_PROVE_SUITE_READ', 2)
    }
    let parsed: unknown
    try {
      parsed = JSON.parse(raw)
    } catch {
      throw new ByteError(`Suite file is not valid JSON: ${file}`, 'BYTE_PROVE_SUITE_PARSE', 2)
    }
    // A bare array is forwarded as-is. An object carrying a prompts/tasks array is unwrapped to
    // that array. Anything else cannot be a task list, so we refuse rather than guess.
    if (Array.isArray(parsed)) {
      if (parsed.length === 0) {
        throw new ByteError(`Suite file has no tasks: ${file}`, 'BYTE_PROVE_SUITE_EMPTY', 2)
      }
      return parsed
    }
    if (parsed && typeof parsed === 'object') {
      const o = parsed as Record<string, unknown>
      const list = o.prompts ?? o.tasks
      if (Array.isArray(list)) {
        if (list.length === 0) {
          throw new ByteError(`Suite file has no tasks: ${file}`, 'BYTE_PROVE_SUITE_EMPTY', 2)
        }
        return list
      }
    }
    throw new ByteError(
      `Suite file must be a JSON array of tasks, or an object with a "prompts"/"tasks" array: ${file}`,
      'BYTE_PROVE_SUITE_SHAPE',
      2,
    )
  }

  // Write the signed proof envelope to a file as pretty-printed JSON. The signature is computed
  // over CANONICAL json by both sides, so pretty-printing the stored file is purely cosmetic and
  // never affects offline verification (verify re-canonicalizes the payload). A note tells the
  // user how to verify it. Printed to stderr so it never pollutes a `--json > file` redirect.
  private writeProof(file: string, envelope: AttestationEnvelope, raw?: string): void {
    // BV-001: write the EXACT server bytes; a JSON.parse -> re-stringify round trip collapses 0.0 to
    // 0 and breaks offline verify. Fall back to re-serialization only if the raw text was unavailable.
    writeFileSync(file, (raw || JSON.stringify(envelope, null, 2)) + '\n', { encoding: 'utf8' })
    if (!this.jsonEnabled()) {
      this.log(
        `${ui.theme.ok('Wrote')} ${ui.theme.accent(file)} - verify it offline with \`bytevion prove verify ${file}\`.`,
      )
    } else {
      this.logToStderr(`Wrote ${file}`)
    }
  }
}
