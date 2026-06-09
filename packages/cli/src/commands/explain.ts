import { Args } from '@oclif/core'

import { BaseCommand } from '../base'
import { fmtUsd, renderTable } from '../lib/output'
import * as ui from '../lib/ui'
import {
  confidenceLabel,
  confidenceTone,
  effectivePricePerMtok,
  extractBilling,
  firstNum,
  fmtBcu,
  fmtPricePerMtok,
  savingsStatusLabel,
  savingsStatusTone,
} from './bill'

// One layer row as exposed by the request detail. The backend names are authoritative;
// a missing layer omits its fields and renders as 0/blank rather than breaking the table.
export interface LayerRow {
  label?: string
  status?: string
  cost_delta_usd?: number
  latency_delta_ms?: number
  tokens_delta?: number
}

// The reconciliation block on the request detail: what the layers sum to, what was
// measured end to end, and the honest unattributed remainder.
export interface ResidualBlock {
  attributed_total_usd?: number
  measured_total_usd?: number
  unattributed_usd?: number
}

// Coerce any JSON-ish value to a finite number, else 0. Used for signed deltas so a
// missing field renders as a clean 0 rather than NaN/-.
const num = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) ? v : Number(v) || 0)

// A *_json field on the request detail may arrive already parsed (object) or as a JSON
// string. Parse strings defensively; never throw on malformed data (a forensic view must
// still render the rest of the report). Exported so the rendering logic is unit-testable.
export function asObject(value: unknown): Record<string, unknown> {
  if (value && typeof value === 'object' && !Array.isArray(value)) return value as Record<string, unknown>
  if (typeof value === 'string' && value.trim()) {
    try {
      const parsed = JSON.parse(value)
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) return parsed as Record<string, unknown>
    } catch {
      // fall through to empty
    }
  }
  return {}
}

// Format a signed dollar delta with an explicit +/- so a layer that ADDED cost reads
// differently from one that saved it. Zero renders as a neutral "0". Exported for tests.
export function signedUsd(value: unknown): string {
  const n = num(value)
  if (n === 0) return '0'
  const body = fmtUsd(Math.abs(n))
  return n > 0 ? `+${body}` : `-${body}`
}

// Signed integer delta (ms / tokens) with a leading +/- and thousands grouping. Exported
// for tests.
export function signedInt(value: unknown, suffix = ''): string {
  const n = Math.round(num(value))
  if (n === 0) return '0'
  const body = Math.abs(n).toLocaleString('en-US')
  return `${n > 0 ? '+' : '-'}${body}${suffix}`
}

// The honest residual: prefer the server's own unattributed_usd; otherwise reconcile it as
// measured - attributed so the line stays truthful even if only the totals were sent.
// Exported so the reconciliation math can be tested without rendering.
export function computeResidual(r: ResidualBlock | undefined): { attributed: number; measured: number; unattributed: number } {
  const block = r ?? {}
  const attributed = num(block.attributed_total_usd)
  const measured = num(block.measured_total_usd)
  const unattributed = block.unattributed_usd !== undefined ? num(block.unattributed_usd) : measured - attributed
  return { attributed, measured, unattributed }
}

// The explicit shape `explain --json` projects (BV-047). metrics and explain both fetched the same
// requestDetail and returned it RAW, so their --json outputs were byte-identical. explain is the
// FORENSIC per-layer attribution view, so its --json mirrors exactly what it renders: the route +
// router confidence, the billing/proof block, the per-layer SIGNED deltas, the honest
// attributed/measured/unattributed reconciliation, the stage-timing waterfall, the finish/
// truncation, and the tools-forwarded-vs-gated counts. This is the per-layer block `metrics` does
// NOT carry, so the two commands' --json shapes are genuinely distinct. Exported for unit tests.
export interface ExplainJson {
  id: string | number | undefined
  route: { alias: string; confidence: number | null }
  billing: {
    bcus: number
    bcu_fee_usd: number
    customer_bill_usd: number
    effective_price_per_mtok: number
    pass_through_usd: number
    premium_usd: number
    value_share_usd: number
    savings_usd: number
    savings_status: string
    confidence_state: string
    confidence_score: number
    baseline_policy_version: number
  }
  layers: Array<{ label: string; status: string; cost_delta_usd: number; latency_delta_ms: number; tokens_delta: number }>
  reconciliation: { attributed_usd: number; measured_usd: number; unattributed_usd: number }
  stage_timings_ms: Record<string, number>
  completion: { finish_reason: string; byte_truncated: boolean }
  tools: { forwarded: number; sent: number; gated: number }
}

export function explainJson(d: any): ExplainJson {
  const bill = extractBilling(d as Record<string, unknown>)
  const tokensTotal = num(d?.tokens_in) + num(d?.tokens_out) || num(d?.tokens)
  const confidence = d?.route_confidence
  const layers: LayerRow[] = Array.isArray(d?.layers) ? d.layers : []
  const { attributed, measured, unattributed } = computeResidual(d?.residual as ResidualBlock | undefined)
  const timings = asObject(d?.stage_timings_json ?? d?.stage_timings)
  const stageTimings: Record<string, number> = {}
  for (const [stage, v] of Object.entries(timings)) {
    const ms = num(v)
    if (Number.isFinite(ms)) stageTimings[stage] = ms
  }
  const before = num(d?.tools_before)
  const after = num(d?.tools_after)
  return {
    id: d?.id ?? d?.request_id,
    route: {
      alias: String(d?.selected_alias ?? d?.routed_model ?? d?.alias ?? '-'),
      confidence: confidence === undefined || confidence === null ? null : num(confidence),
    },
    billing: {
      bcus: bill.bcuTotal,
      bcu_fee_usd: bill.bcuFeeUsd,
      customer_bill_usd: bill.customerBillUsd,
      effective_price_per_mtok: bill.effectivePricePerMtok || effectivePricePerMtok(bill.customerBillUsd, tokensTotal),
      pass_through_usd: bill.passThroughUsd,
      premium_usd: bill.premiumUsd,
      value_share_usd: bill.valueShareUsd,
      savings_usd: firstNum(d?.savings_usd, d?.byte_savings_usd, d?.total_savings_usd),
      savings_status: bill.savingsStatus,
      confidence_state: bill.confidenceState,
      confidence_score: bill.confidenceScore,
      baseline_policy_version: bill.baselinePolicyVersion,
    },
    layers: layers.map((l) => ({
      label: String(l.label ?? '-'),
      status: String(l.status ?? '-'),
      cost_delta_usd: num(l.cost_delta_usd),
      latency_delta_ms: num(l.latency_delta_ms),
      tokens_delta: num(l.tokens_delta),
    })),
    reconciliation: { attributed_usd: attributed, measured_usd: measured, unattributed_usd: unattributed },
    stage_timings_ms: stageTimings,
    completion: { finish_reason: String(d?.finish_reason ?? '-'), byte_truncated: Boolean(d?.byte_truncated) },
    tools: { forwarded: after, sent: before, gated: Math.max(0, before - after) },
  }
}

export default class Explain extends BaseCommand {
  static description =
    'Forensic per-layer attribution for a single request: route + confidence, signed per-layer cost/latency/token deltas, the honest unattributed residual, the stage-timing waterfall, finish reason / truncation, and which tools were forwarded vs gated.'

  static examples = ['<%= config.bin %> explain 1429', '<%= config.bin %> explain 1429 --json', '<%= config.bin %> requests  # to find an id']

  static args = {
    'request-id': Args.string({ description: 'Request id (from `bytevion requests` or the dashboard)', required: true }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(Explain)
    this.requireToken(flags)
    const id = args['request-id']
    const detail: any = await this.api(flags).requestDetail(id)
    // BV-047: project the forensic per-layer view rather than returning the raw detail (which
    // metrics also returns), so the two commands' --json shapes are genuinely distinct.
    if (this.jsonEnabled()) return explainJson(detail)

    this.renderRoute(detail)
    this.renderBilling(detail)
    this.renderLayers(detail)
    this.renderResidual(detail)
    this.renderTimings(detail)
    this.renderFinish(detail)
    this.renderTools(detail)
    return detail
  }

  // The Wave-4 billing + proof block: BCUs are the headline unit (the metered total + fee), the
  // customer bill + effective $/MTok, and the savings recast as a confidence-LABELLED PROOF -
  // the savings_usd value stays shown, qualified by its status (verified/sampled/estimated/...)
  // and the request's confidence (state + score) and the baseline policy version it was priced
  // against. Every field is read with a default, so an OLD server with none of these present
  // renders a clean zero/neutral block instead of breaking the forensic report.
  private renderBilling(d: any): void {
    const bill = extractBilling(d as Record<string, unknown>)
    const tokensTotal = num(d.tokens_in) + num(d.tokens_out) || num(d.tokens)
    const pricePerMtok = bill.effectivePricePerMtok || effectivePricePerMtok(bill.customerBillUsd, tokensTotal)
    this.log('')
    this.log(`  ${ui.theme.bold('Billing')} (BCU ledger - real money; savings below is a confidence-labelled proof)`)
    this.log(`    BCUs metered                 ${fmtBcu(bill.bcuTotal)}   fee ${fmtUsd(bill.bcuFeeUsd)}`)
    this.log(`    customer bill                ${fmtUsd(bill.customerBillUsd)}   ($/MTok ${fmtPricePerMtok(pricePerMtok, tokensTotal)})`)
    this.log(`    pass-through / premium       ${fmtUsd(bill.passThroughUsd)} / ${fmtUsd(bill.premiumUsd)}`)
    this.log(`    value-share                  ${fmtUsd(bill.valueShareUsd)}`)
    // The savings proof: the value (legacy key, signed) + its status + the confidence behind it.
    const savingsUsd = firstNum(d.savings_usd, d.byte_savings_usd, d.total_savings_usd)
    const statusTone = savingsStatusTone(bill.savingsStatus)
    const confTone = confidenceTone(bill.confidenceState)
    this.log(
      `    savings (proof)              ${signedUsd(savingsUsd)}   ${statusTone(savingsStatusLabel(bill.savingsStatus))}`,
    )
    this.log(
      `    confidence                   ${confTone(confidenceLabel(bill.confidenceState, bill.confidenceScore))}   · baseline policy v${bill.baselinePolicyVersion}`,
    )
  }

  // The route taken and how confident the router was. selected_alias is the model Byte
  // routed to; route_confidence is the router's own confidence in that choice.
  private renderRoute(d: any): void {
    const alias = String(d.selected_alias ?? d.routed_model ?? d.alias ?? '-')
    const confidence = d.route_confidence
    const confText = confidence === undefined || confidence === null ? 'n/a' : `${(num(confidence) * (num(confidence) <= 1 ? 100 : 1)).toFixed(1)}%`
    this.log('')
    this.log(`  ${ui.theme.bold('Route')}        ${ui.theme.accent(alias)}   confidence ${confText}`)
    // The decision trace, when present, names WHY this route was chosen (the router's
    // recorded reasons / candidate set). Render its headline reason if it carries one.
    const trace = asObject(d.decision_trace_json ?? d.decision_trace)
    const reason = trace.reason ?? trace.route_reason ?? trace.router_reason
    if (typeof reason === 'string' && reason) this.log(`               ${ui.theme.muted(reason)}`)
  }

  // The per-layer signed-delta table: each optimization layer's contribution to cost,
  // latency, and tokens. Signs are explicit so a layer that ADDED cost/latency is visible,
  // not hidden behind an absolute number. renderTable TSV-falls-back when piped.
  private renderLayers(d: any): void {
    const layers: LayerRow[] = Array.isArray(d.layers) ? d.layers : []
    this.log('')
    this.log(`  ${ui.theme.bold('Layers')} (signed deltas vs the unoptimized call)`)
    if (!layers.length) {
      this.log(`    ${ui.theme.muted('no per-layer attribution recorded for this request')}`)
      return
    }
    const rows = layers.map((l) => [
      String(l.label ?? '-'),
      String(l.status ?? '-'),
      signedUsd(l.cost_delta_usd),
      signedInt(l.latency_delta_ms, 'ms'),
      signedInt(l.tokens_delta, 'tok'),
    ])
    this.log(renderTable(['Layer', 'Status', 'Cost ', 'Latency ', 'Tokens '], rows))
  }

  // The honest reconciliation: what the layers ADD UP to (attributed), what was actually
  // MEASURED end to end, and the residual the layers could not explain. Labeled as
  // attribution (not causal proof): a non-zero residual is shown, never silently absorbed.
  private renderResidual(d: any): void {
    const { attributed, measured, unattributed } = computeResidual(d.residual as ResidualBlock | undefined)
    this.log('')
    this.log(`  ${ui.theme.bold('Reconciliation')}`)
    this.log(`    attributed (sum of layers)   ${signedUsd(attributed)}`)
    this.log(`    measured (end to end)        ${signedUsd(measured)}`)
    const tag = unattributed === 0 ? ui.theme.ok('fully attributed') : ui.theme.warn('unexplained residual')
    this.log(`    unattributed residual        ${signedUsd(unattributed)}   ${tag}`)
    this.log(`    ${ui.theme.muted('attribution, not causal proof: the residual is what the layer model did not explain')}`)
  }

  // The stage-timing waterfall: where the wall-clock went, stage by stage, with a tiny
  // proportional bar so the dominant stage is obvious at a glance.
  private renderTimings(d: any): void {
    const timings = asObject(d.stage_timings_json ?? d.stage_timings)
    const entries = Object.entries(timings)
      .map(([stage, v]) => [stage, num(v)] as [string, number])
      .filter(([, ms]) => Number.isFinite(ms))
    this.log('')
    this.log(`  ${ui.theme.bold('Stage timings')} (waterfall)`)
    if (!entries.length) {
      this.log(`    ${ui.theme.muted('no stage timings recorded')}`)
      return
    }
    const max = Math.max(...entries.map(([, ms]) => ms), 1)
    const labelWidth = Math.min(24, Math.max(...entries.map(([s]) => s.length)))
    for (const [stage, ms] of entries) {
      const barLen = Math.max(0, Math.round((ms / max) * 24))
      const bar = '█'.repeat(barLen)
      this.log(`    ${stage.padEnd(labelWidth)}  ${String(Math.round(ms)).padStart(7)}ms  ${ui.theme.muted(bar)}`)
    }
  }

  // Why generation stopped and whether Byte had to truncate the output. byte_truncated is
  // Byte's own truncation flag; finish_reason is the upstream provider's stop reason.
  private renderFinish(d: any): void {
    const finish = String(d.finish_reason ?? '-')
    const truncated = Boolean(d.byte_truncated)
    this.log('')
    this.log(`  ${ui.theme.bold('Completion')}`)
    this.log(`    finish_reason  ${finish}`)
    if (truncated) {
      this.log(`    ${ui.theme.warn('byte_truncated: output was truncated to fit the model cap or budget')}`)
    } else {
      this.log(`    ${ui.theme.muted('byte_truncated: no')}`)
    }
  }

  // Tools forwarded vs gated: how many tool definitions the caller sent (tools_before) and
  // how many actually reached the model (tools_after). A drop means the tool-contract gate
  // dropped some, which is exactly what an agentic debugger needs to see.
  private renderTools(d: any): void {
    const before = d.tools_before
    const after = d.tools_after
    if (before === undefined && after === undefined) return
    const b = num(before)
    const a = num(after)
    this.log('')
    this.log(`  ${ui.theme.bold('Tools')}`)
    const gated = b - a
    const note = gated > 0 ? ui.theme.warn(`${gated} gated (dropped before the model)`) : ui.theme.ok('all forwarded')
    this.log(`    forwarded ${a} of ${b} sent   ${note}`)
  }
}
