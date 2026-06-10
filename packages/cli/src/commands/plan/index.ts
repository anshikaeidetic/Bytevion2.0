import { Args, Flags } from '@oclif/core'

import { BaseCommand } from '../../base'
import { fmtUsd, renderTable } from '../../lib/output'
import { interactive } from '../../lib/tty'
import * as ui from '../../lib/ui'

// `bytevion plan "<task>"` - the Byte Agent Workload Planner (BAWP). It compiles a coding
// task (or a recorded session) into a NO-EXECUTION costed step DAG over models / routes /
// caches / parallelism - an EXPLAIN PLAN for an agent's whole LLM workload - and renders it.
//
// The numbers are Bytevion's OWN calibrated projections, drawn from its paired
// projected-vs-actual ledger keyed on a deterministic work_class_hash. They are never
// byte-exact and never provider-countersigned. A node priced from too few historical
// observations (evidence_n below the plan's min_evidence_n floor, or a cold cost model) is
// labeled "estimated" so the reader knows it is the cold projection, not calibrated history.
// "never-worse" is asserted STRICTLY vs the rendered baseline plan, never as an absolute.
//
// The rendering is split into pure, exported functions over the PLAN IR the BACKEND emits, so
// the whole report tests without a server (see plan.test.ts); the command only wires the api
// client to feed them. --json returns the raw IR untouched for machine consumers.

// --- PLAN IR types (the backend is authoritative; the CLI renders, it does not compute) ---

// The signature over the plan payload is a byte_attest envelope (the K1 keystone). We only
// read its identifying fields for display; the offline verifier lives in lib/attest.ts.
export interface PlanSignature {
  schema_version?: string
  payload_sha256?: string
  signed_at?: string
  key_fingerprint?: string
  signature?: string
  [k: string]: unknown
}

// One node of the costed DAG. Deltas are SIGNED relative to the per-node baseline choice:
// a negative cost/latency delta means the planned lane is cheaper/faster on that node.
export interface PlanNode {
  node_id: string
  depends_on: string[]
  kind: string
  work_class_hash: string
  selected_alias: string
  selected_lane: string // precision | efficiency
  layer_plan: unknown // a compact per-node optimization layer plan (object or list)
  projected_cost_delta_usd: number
  projected_latency_delta_ms: number
  cache_hit_probability: number
  evidence_n: number
  cost_model_source: string // calibrated | cold | mixed
  // Present only on an --execute response: the realized deltas + how they were attributed.
  actual_cost_delta_usd?: number
  actual_latency_delta_ms?: number
  reconciled_by?: string // "request_id"
  status?: string
}

export interface PlanIr {
  plan_hash: string
  status: string
  cost_model_source: string // calibrated | cold | mixed
  min_evidence_n: number
  projected_cost_usd: number
  projected_latency_ms: number
  projected_tokens_saved: number
  baseline_cost_usd: number
  baseline_latency_ms: number
  dominance_status: string
  plan_signature: PlanSignature
  nodes: PlanNode[]
  // The execute response echoes the IR with reconciled nodes; the id is needed to call execute
  // when the user did not pass one explicitly. The server returns a numeric plan_id in the IR
  // and the execute route also accepts the 64-hex plan_hash, so either identifier works.
  plan_id?: number | string
}

// --- coercion / formatting helpers (defensive: a sparse IR must render cleanly, never NaN) ---

const num = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) ? v : Number(v) || 0)

// Signed dollar delta with an explicit +/- so a node that ADDED cost reads differently from
// one that saved it; neutral "0" for zero. Mirrors explain's signed formatting vocabulary.
export function signedUsd(value: unknown): string {
  const n = num(value)
  if (n === 0) return '0'
  const body = fmtUsd(Math.abs(n))
  return n > 0 ? `+${body}` : `-${body}`
}

// Signed integer delta (ms) with grouping and an explicit sign; neutral "0" for zero.
export function signedMs(value: unknown): string {
  const n = Math.round(num(value))
  if (n === 0) return '0'
  return `${n > 0 ? '+' : '-'}${Math.abs(n).toLocaleString('en-US')}ms`
}

// A probability in [0,1] (or already a percent) rendered as a tidy whole-ish percent.
export function fmtProb(value: unknown): string {
  const n = num(value)
  const scaled = n <= 1 ? n * 100 : n
  return `${scaled.toFixed(0)}%`
}

// True when a node's price rests on the COLD projection rather than calibrated history: either
// its own cost model is cold, or it has fewer paired observations than the plan's evidence
// floor. Such a node is labeled "estimated" so its number is never read as calibrated truth.
// `minEvidenceN` is the plan-level floor; a node at/above it on a calibrated/mixed source is
// treated as calibrated.
export function isEstimated(node: Pick<PlanNode, 'evidence_n' | 'cost_model_source'>, minEvidenceN: number): boolean {
  const source = String(node.cost_model_source ?? '').toLowerCase()
  if (source === 'cold') return true
  const floor = Number.isFinite(minEvidenceN) ? Math.max(0, minEvidenceN) : 0
  return num(node.evidence_n) < floor
}

// A compact one-line summary of a node's layer_plan for the table. The backend may send an
// object (layer -> on/off or a short tag) or an ordered list of layer names; either folds to a
// short "a, b, c" string. An empty/absent plan reads as "-". Never throws on odd shapes.
export function summarizeLayerPlan(layerPlan: unknown): string {
  const parts = layerPlanParts(layerPlan)
  if (!parts.length) return '-'
  // Keep the row compact: show the first few layers, then a "+N" overflow marker.
  const MAX = 4
  if (parts.length <= MAX) return parts.join(', ')
  return `${parts.slice(0, MAX).join(', ')} +${parts.length - MAX}`
}

// Flatten a layer_plan into an ordered list of short labels. Pure + exported for tests.
//   ["dedup","route"]                 -> ["dedup", "route"]
//   {dedup:true, cache:false, route:"strong"} -> ["dedup", "route:strong"]  (off layers dropped)
//   [{layer:"dedup"},{name:"route"}]  -> ["dedup", "route"]
export function layerPlanParts(layerPlan: unknown): string[] {
  if (layerPlan === null || layerPlan === undefined) return []
  if (Array.isArray(layerPlan)) {
    return layerPlan
      .map((item) => {
        if (typeof item === 'string') return item
        if (item && typeof item === 'object') {
          const o = item as Record<string, unknown>
          const label = o.layer ?? o.name ?? o.id
          if (typeof label !== 'string' || !label) return ''
          const val = o.value ?? o.mode ?? o.status
          return typeof val === 'string' && val && val !== 'on' && val !== 'true'
            ? `${label}:${val}`
            : label
        }
        return ''
      })
      .filter(Boolean)
  }
  if (typeof layerPlan === 'object') {
    const o = layerPlan as Record<string, unknown>
    const out: string[] = []
    for (const [key, raw] of Object.entries(o)) {
      // Off / disabled layers are not part of the plan, so drop them from the summary.
      if (raw === false || raw === 'off' || raw === 'false' || raw === 0 || raw === null) continue
      if (raw === true || raw === 'on' || raw === 'true') out.push(key)
      else if (typeof raw === 'string' || typeof raw === 'number') out.push(`${key}:${raw}`)
      else out.push(key)
    }
    return out
  }
  return []
}

// A short, friendly word for a dominance verdict vs the baseline plan. The planner only ever
// SHIPS a plan that is never-worse (it falls back to the baseline otherwise), so "dominant" /
// "neutral" are the live never-worse-vs-baseline cases; "regressed" is shown verbatim if the
// server ever returns it.
//
// BV-029: the antonym "dominated" is no longer collapsed into the positive "dominant" verdict.
// The backend's verdict set is dominant | partial | neutral | regressed; any other token
// (including a stray "dominated", or "partial") passes through verbatim so a losing or
// unrecognized verdict can never be dressed up as a never-worse win.
export function dominanceWord(status: string): string {
  switch (String(status ?? '').toLowerCase()) {
    case 'dominant':
      return 'dominant (never-worse vs baseline)'
    case 'neutral':
      return 'neutral (never-worse vs baseline)'
    case 'regressed':
      return 'regressed'
    default:
      return String(status || 'n/a')
  }
}

// Resolve the plan id to call --execute with: an explicit plan_id wins, else the plan_hash.
export function planIdOf(ir: Pick<PlanIr, 'plan_id' | 'plan_hash'>): string {
  return String(ir.plan_id ?? ir.plan_hash ?? '')
}

// --- pure renderers: each returns the lines to print, so they test without a server ---

// The DAG table: one row per node with its selected alias + lane, a compact layer plan, the
// projected cost/latency deltas, the cache-hit probability, and the evidence count. A node
// priced off the cold projection is tagged "estimated" in its source cell.
export function renderNodesTable(ir: PlanIr): string {
  const nodes = Array.isArray(ir.nodes) ? ir.nodes : []
  const rows = nodes.map((n) => {
    const estimated = isEstimated(n, ir.min_evidence_n)
    const source = estimated ? 'estimated' : String(n.cost_model_source ?? '-')
    return [
      String(n.node_id ?? '-'),
      String(n.kind ?? '-'),
      String(n.selected_alias ?? '-'),
      String(n.selected_lane ?? '-'),
      summarizeLayerPlan(n.layer_plan),
      signedUsd(n.projected_cost_delta_usd),
      signedMs(n.projected_latency_delta_ms),
      fmtProb(n.cache_hit_probability),
      `${num(n.evidence_n)}`,
      source,
    ]
  })
  return renderTable(
    ['Node', 'Kind', 'Alias', 'Lane', 'Layers', 'Cost Δ', 'Latency Δ', 'Cache', 'Evidence', 'Source'],
    rows,
  )
}

// The plan totals vs the baseline plan, plus tokens saved. Returns formatted display strings
// (not lines) so the command can lay them out and a test can assert the numbers directly.
export interface PlanTotalsView {
  planCost: string
  baselineCost: string
  costDelta: string
  planLatency: string
  baselineLatency: string
  latencyDelta: string
  tokensSaved: string
}

export function planTotalsView(ir: PlanIr): PlanTotalsView {
  const planCost = num(ir.projected_cost_usd)
  const baseCost = num(ir.baseline_cost_usd)
  const planLat = num(ir.projected_latency_ms)
  const baseLat = num(ir.baseline_latency_ms)
  return {
    planCost: fmtUsd(planCost),
    baselineCost: fmtUsd(baseCost),
    costDelta: signedUsd(planCost - baseCost),
    planLatency: `${Math.round(planLat).toLocaleString('en-US')}ms`,
    baselineLatency: `${Math.round(baseLat).toLocaleString('en-US')}ms`,
    latencyDelta: signedMs(planLat - baseLat),
    tokensSaved: num(ir.projected_tokens_saved).toLocaleString('en-US'),
  }
}

// The plan_signature head/fingerprint line: the attestation that binds this exact plan,
// identified by its key fingerprint + payload hash head (never the full signature).
export function signatureLine(sig: PlanSignature | undefined): string {
  const s = sig ?? {}
  const fp = typeof s.key_fingerprint === 'string' && s.key_fingerprint ? s.key_fingerprint : 'unsigned'
  const hashHead =
    typeof s.payload_sha256 === 'string' && s.payload_sha256 ? `${s.payload_sha256.slice(0, 16)}…` : '-'
  const schema = typeof s.schema_version === 'string' && s.schema_version ? s.schema_version : '-'
  return `key ${fp} · payload ${hashHead} · ${schema}`
}

// The projected-vs-actual reconciliation table for an --execute response: per node, what was
// projected, what actually happened, the residual, and how it was attributed (by request_id).
// Nodes without an actual yet (e.g. a skipped/failed node) render their actuals as "-".
export function renderReconciliation(ir: PlanIr): string {
  const nodes = Array.isArray(ir.nodes) ? ir.nodes : []
  const rows = nodes.map((n) => {
    const hasActual = n.actual_cost_delta_usd !== undefined || n.actual_latency_delta_ms !== undefined
    const projCost = num(n.projected_cost_delta_usd)
    const projLat = num(n.projected_latency_delta_ms)
    const actCost = num(n.actual_cost_delta_usd)
    const actLat = num(n.actual_latency_delta_ms)
    return [
      String(n.node_id ?? '-'),
      String(n.selected_alias ?? '-'),
      signedUsd(projCost),
      hasActual ? signedUsd(actCost) : '-',
      hasActual ? signedUsd(actCost - projCost) : '-',
      signedMs(projLat),
      hasActual ? signedMs(actLat) : '-',
      n.reconciled_by ? String(n.reconciled_by) : '-',
    ]
  })
  return renderTable(
    ['Node', 'Alias', 'Proj Cost Δ', 'Actual Cost Δ', 'Residual', 'Proj Lat Δ', 'Actual Lat Δ', 'Reconciled by'],
    rows,
  )
}

export default class Plan extends BaseCommand {
  static description =
    'EXPLAIN PLAN for an agent workload: compile a task into a NO-EXECUTION costed step DAG over models, routes, caches, and parallelism, priced from Bytevion\'s own calibrated projected-vs-actual ledger, proven never-worse vs a naive baseline plan, and emitted with a per-org signed plan attestation - all before one provider token is spent.'

  static examples = [
    '<%= config.bin %> plan "Refactor the auth module and add tests"',
    '<%= config.bin %> plan "Summarize this PR" --model byte-2-deepseek-chat',
    '<%= config.bin %> plan "Investigate the flaky test" --execute',
    '<%= config.bin %> plan --from-session 1429',
    '<%= config.bin %> plan "Explain this trace" --json',
  ]

  static args = {
    task: Args.string({ description: 'The coding task to compile into a costed plan', required: false }),
  }

  static flags = {
    model: Flags.string({ description: 'Bias the plan toward a model id (byte alias) or "auto"' }),
    preset: Flags.string({ description: 'Plan under a named optimization preset' }),
    'from-session': Flags.string({
      description: 'Compile a recorded session\'s counterfactual plan (a request/session id) instead of a fresh task',
    }),
    execute: Flags.boolean({
      description: 'Run the signed plan, then print the projected-vs-actual reconciliation per node (spends provider tokens)',
      default: false,
    }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(Plan)
    await this.requireToken(flags)
    const api = this.api(flags)

    const fromSession = flags['from-session'] as string | undefined
    if (!args.task && !fromSession) {
      this.error('Provide a task, or use --from-session <id>.', { code: 'BYTE_USAGE', exit: 2 })
    }
    // The task text the planner compiles. With --from-session the recorded turns drive the
    // plan, so the task arg is optional and a short label is enough for the call.
    const task = args.task ?? `session:${fromSession}`

    const spin = !this.jsonEnabled() && interactive() ? await ui.spinner() : null
    spin?.start('Compiling the workload plan (no provider call)…')
    let ir: PlanIr
    try {
      ir = (await api.planDryRun(task, {
        model: flags.model,
        preset: flags.preset,
        fromSession,
      })) as PlanIr
    } finally {
      spin?.stop('Plan compiled')
    }

    // --execute runs the signed plan and reconciles. We keep the dry-run IR for context, then
    // call execute with the plan id the server assigned, and render the reconciliation.
    if (flags.execute) {
      return this.runExecute(api, ir)
    }

    if (this.jsonEnabled()) return ir
    this.renderPlan(ir)
    return ir
  }

  // Run the compiled plan and reconcile projected-vs-actual. --json returns the raw execute IR
  // (every node carries actual deltas + reconciled_by). The human view prints the plan header
  // again (so the totals are in view) then the per-node reconciliation table.
  private async runExecute(api: ReturnType<BaseCommand['api']>, dryRun: PlanIr): Promise<unknown> {
    const planId = planIdOf(dryRun)
    if (!planId) {
      this.error('The compiled plan has no id to execute.', { code: 'BYTE_PLAN_NO_ID', exit: 1 })
    }
    const spin = !this.jsonEnabled() && interactive() ? await ui.spinner() : null
    spin?.start('Executing the signed plan…')
    let executed: PlanIr
    try {
      executed = (await api.planExecute(planId)) as PlanIr
    } finally {
      spin?.stop('Plan executed')
    }

    if (this.jsonEnabled()) return executed

    this.renderPlanHeader(executed)
    this.log('')
    this.log(`  ${ui.theme.bold('Reconciliation')} (projected vs actual, attributed by request_id)`)
    this.log(renderReconciliation(executed))
    this.log(
      `  ${ui.theme.muted('Residual = actual − projected. Costs are Bytevion\'s own calibrated projections, not byte-exact or provider-countersigned.')}`,
    )
    this.log('')
    return executed
  }

  // The full EXPLAIN PLAN view: the node DAG, the totals vs the baseline plan, the dominance
  // verdict, and the plan signature - with the honesty guardrails stated in-line.
  private renderPlan(ir: PlanIr): void {
    this.renderPlanHeader(ir)
    this.log('')
    this.log(`  ${ui.theme.bold('Plan DAG')} (per-node projections vs the per-node baseline)`)
    this.log(renderNodesTable(ir))
    const anyEstimated = (Array.isArray(ir.nodes) ? ir.nodes : []).some((n) => isEstimated(n, ir.min_evidence_n))
    if (anyEstimated) {
      this.log(
        `  ${ui.theme.muted(`"estimated" = priced from the cold projection (evidence below the ${num(ir.min_evidence_n)}-sample floor), not calibrated history.`)}`,
      )
    }
    this.log('')
  }

  // The header block shared by the plan view and the execute view: totals vs baseline, the
  // dominance verdict, evidence/source context, and the signed plan attestation.
  private renderPlanHeader(ir: PlanIr): void {
    const t = planTotalsView(ir)
    this.log('')
    this.log(`  ${ui.theme.bold('Plan')} ${ui.theme.accent(String(ir.plan_hash ?? '-'))}   status ${String(ir.status ?? '-')}`)
    this.log('')
    this.log(`  ${''.padEnd(14)}${'Plan'.padEnd(18)}${'Baseline'.padEnd(18)}Δ`)
    this.log(`  ${'Cost'.padEnd(14)}${t.planCost.padEnd(18)}${t.baselineCost.padEnd(18)}${t.costDelta}`)
    this.log(`  ${'Latency'.padEnd(14)}${t.planLatency.padEnd(18)}${t.baselineLatency.padEnd(18)}${t.latencyDelta}`)
    this.log('')
    this.log(`  Tokens saved   ${t.tokensSaved} (projected)`)
    this.log(`  Cost model     ${String(ir.cost_model_source ?? '-')} · min evidence ${num(ir.min_evidence_n)} samples`)
    this.log(`  Dominance      ${this.dominanceColored(ir.dominance_status)}`)
    this.log(`  Signature      ${ui.theme.muted(signatureLine(ir.plan_signature))}`)
  }

  // Colorize the dominance verdict for the human view; the words themselves are honest
  // (never-worse strictly vs the rendered baseline). BV-029: only the real winning token
  // "dominant" reads green; "neutral" is the muted never-worse case; a regression is loud;
  // anything else (including a stray "dominated") is muted so a non-win is never coloured as one.
  private dominanceColored(status: string): string {
    const word = dominanceWord(status)
    const s = String(status ?? '').toLowerCase()
    if (s === 'dominant') return ui.theme.ok(word)
    if (s === 'regressed') return ui.theme.bad(word)
    return ui.theme.muted(word)
  }
}
