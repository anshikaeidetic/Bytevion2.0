import { Args } from '@oclif/core'

import { BaseCommand } from '../base'
import { fmtNum, fmtUsd, num, renderTable } from '../lib/output'
import * as ui from '../lib/ui'
import { confidenceLabel, extractBilling, firstNum, savingsStatusLabel } from './bill'
import { asObject, computeResidual, LayerRow, ResidualBlock, signedInt, signedUsd } from './explain'

// The full per-request story: cost movement, token movement by typed layer, cache truth,
// transcript mutations (or the verbatim stamp), the verifier/repair ladder, and the stage
// waterfall. Every field reads defensively so a pre-0107 row (no typed layers, no
// forensics) still renders an honest, smaller report.

export interface InspectJson {
  id: string | number | undefined
  model: string
  status: string
  cost: {
    would_have_paid_usd: number
    bill_usd: number
    savings_usd: number
    savings_status: string
    confidence_state: string
    confidence_score: number
    channels: Record<string, number>
    provider_cached_discount_usd: number
  }
  cache: {
    served_from_cache: boolean
    response_reuse_kind: string
    provider_cached_tokens: number
    provider_cached_discount_usd: number
    kv_plan_overlap_tokens: number
    kv_plan_overlap_rate: number
  }
  context: { trimmed_tokens: number; trim_source: string }
  layers: Array<{ label: string; status: string; unit: string; informational: boolean; cost_delta_usd: number; latency_delta_ms: number; tokens_delta: number }>
  mutations: { agentic_carveout: boolean; style_mutations: unknown[]; injected_system_prompts: unknown[]; content_risk: unknown[] }
  verifier: { receipts: Array<{ verifier_type: string; claim_id: string; passed: boolean; score: number }>; repair_attempts: number; repair_status: string }
  reconciliation: { attributed_usd: number; measured_usd: number; unattributed_usd: number }
  stage_timings_ms: Record<string, number>
}

function forensicsOf(detail: any): Record<string, any> {
  const block = asObject(detail?.forensics)
  if (Object.keys(block).length) return block
  return asObject(detail?.forensics_json)
}

function cacheBlock(detail: any): InspectJson['cache'] {
  const forensics = forensicsOf(detail)
  const cache = asObject(forensics.cache ?? detail?.cache)
  return {
    served_from_cache: Boolean(cache.served_from_cache ?? detail?.provider_call_skipped),
    response_reuse_kind: String(cache.response_reuse_kind ?? detail?.response_cache_status ?? ''),
    provider_cached_tokens: num(cache.provider_cached_tokens ?? detail?.provider_cached_tokens),
    provider_cached_discount_usd: num(cache.provider_cached_discount_usd ?? detail?.provider_cached_discount_usd),
    kv_plan_overlap_tokens: num(cache.kv_plan_overlap_tokens ?? detail?.kv_hit_tokens),
    kv_plan_overlap_rate: num(cache.kv_plan_overlap_rate ?? detail?.kv_hit_rate),
  }
}

export function inspectJson(detail: any, trace?: any): InspectJson {
  const bill = extractBilling(detail as Record<string, unknown>)
  const forensics = forensicsOf(detail)
  const mutations = asObject(forensics.mutations)
  const layers: LayerRow[] = Array.isArray(detail?.layers) ? detail.layers : []
  const { attributed, measured, unattributed } = computeResidual(detail?.residual as ResidualBlock | undefined)
  const timings = asObject(detail?.stage_timings_json ?? detail?.stage_timings)
  const stageTimings: Record<string, number> = {}
  for (const [stage, value] of Object.entries(timings)) {
    const ms = num(value)
    if (Number.isFinite(ms) && ms !== 0) stageTimings[stage] = ms
  }
  const receipts = Array.isArray(trace?.receipts) ? trace.receipts : []
  return {
    id: detail?.id ?? detail?.request_id,
    model: String(detail?.routed_model ?? detail?.selected_alias ?? detail?.alias ?? '-'),
    status: String(detail?.status ?? '-'),
    cost: {
      would_have_paid_usd: firstNum(detail?.raw_cost_usd, detail?.cost?.raw_usd),
      bill_usd: firstNum(detail?.byte_cost_usd, detail?.cost?.byte_usd, detail?.cost_usd),
      savings_usd: firstNum(detail?.savings_usd, detail?.cost?.savings_usd),
      savings_status: bill.savingsStatus,
      confidence_state: bill.confidenceState,
      confidence_score: bill.confidenceScore,
      channels: {
        routing: num(detail?.routing_savings_usd),
        compression: num(detail?.compression_savings_usd),
        cache: num(detail?.cache_savings_usd),
        runtime: num(detail?.runtime_savings_usd),
        unattributed: num(detail?.unattributed_savings_usd),
      },
      provider_cached_discount_usd: num(detail?.provider_cached_discount_usd),
    },
    cache: cacheBlock(detail),
    context: {
      trimmed_tokens: num(detail?.context_trimmed_tokens),
      trim_source: String(detail?.context_trim_source ?? ''),
    },
    layers: layers.map((l: any) => ({
      label: String(l.label ?? '-'),
      status: String(l.status ?? '-'),
      unit: String(l.unit ?? ''),
      informational: Boolean(l.informational),
      cost_delta_usd: num(l.cost_delta_usd),
      latency_delta_ms: num(l.latency_delta_ms),
      tokens_delta: num(l.tokens_delta),
    })),
    mutations: {
      agentic_carveout: Boolean(forensics.agentic_carveout),
      style_mutations: Array.isArray(mutations.style_mutations) ? mutations.style_mutations : [],
      injected_system_prompts: Array.isArray(mutations.injected_system_prompts) ? mutations.injected_system_prompts : [],
      content_risk: Array.isArray(mutations.content_risk) ? mutations.content_risk : [],
    },
    verifier: {
      receipts: receipts.map((r: any) => ({
        verifier_type: String(r.verifier_type ?? '-'),
        claim_id: String(r.claim_id ?? ''),
        passed: Boolean(r.passed),
        score: num(r.score),
      })),
      repair_attempts: num(detail?.repair_attempts),
      repair_status: String(detail?.repair_status ?? ''),
    },
    reconciliation: { attributed_usd: attributed, measured_usd: measured, unattributed_usd: unattributed },
    stage_timings_ms: stageTimings,
  }
}

// Pure render so the report is snapshot-testable without a server. Each line is pushed
// whole; the command prints them verbatim.
export function inspectLines(report: InspectJson): string[] {
  const plain = Boolean(process.env.NO_COLOR) || process.env.BYTE_PLAIN === '1'
  const bold = (s: string) => (plain ? s : ui.theme.bold(s))
  const muted = (s: string) => (plain ? s : ui.theme.muted(s))
  const lines: string[] = []
  lines.push(`${bold(`Request ${report.id ?? '-'}`)}  ${report.model}  ${report.status}`)

  lines.push('')
  lines.push(bold('Cost movement'))
  lines.push(`  would have paid   ${fmtUsd(report.cost.would_have_paid_usd)}`)
  lines.push(`  billed            ${fmtUsd(report.cost.bill_usd)}`)
  lines.push(
    `  saved             ${fmtUsd(report.cost.savings_usd)}  (${savingsStatusLabel(report.cost.savings_status)}, ${confidenceLabel(report.cost.confidence_state, report.cost.confidence_score)})`,
  )
  const channels = Object.entries(report.cost.channels).filter(([, value]) => value !== 0)
  for (const [name, value] of channels) lines.push(`    ${name.padEnd(14)} ${signedUsd(value)}`)
  if (report.cost.provider_cached_discount_usd !== 0) {
    lines.push(`  provider discount ${fmtUsd(report.cost.provider_cached_discount_usd)}  ${muted('(the provider’s own cache pricing - not Byte savings)')}`)
  }

  lines.push('')
  lines.push(bold('Cache truth'))
  lines.push(`  served from cache   ${report.cache.served_from_cache ? `yes (${report.cache.response_reuse_kind || 'response'})` : 'no'}`)
  lines.push(`  provider discount   ${report.cache.provider_cached_tokens ? `${fmtNum(report.cache.provider_cached_tokens)} tokens / ${fmtUsd(report.cache.provider_cached_discount_usd)}` : 'none reported'}`)
  lines.push(`  plan overlap        ${report.cache.kv_plan_overlap_tokens ? `${fmtNum(report.cache.kv_plan_overlap_tokens)} tokens ${muted('(planning telemetry, never a serve)')}` : 'none'}`)
  if (report.context.trimmed_tokens > 0) {
    lines.push(`  context trimmed     ${fmtNum(report.context.trimmed_tokens)} tokens ${muted(`(${report.context.trim_source || 'unknown'} - surfaced, never savings)`)}`)
  }

  if (report.layers.length) {
    lines.push('')
    lines.push(bold('Token & cost movement by layer'))
    lines.push(
      renderTable(
        ['Layer', 'Status', 'Cost', 'Latency', 'Tokens'],
        report.layers.map((l) => [
          l.informational && !plain ? ui.theme.muted(l.label) : l.label,
          l.status,
          signedUsd(l.cost_delta_usd),
          signedInt(l.latency_delta_ms, 'ms'),
          signedInt(l.tokens_delta),
        ]),
      ),
    )
  }

  lines.push('')
  lines.push(bold('Transcript mutations'))
  const mutationCount = report.mutations.style_mutations.length + report.mutations.injected_system_prompts.length
  if (report.mutations.agentic_carveout && mutationCount === 0) {
    lines.push('  none - verbatim (agentic carve-out)')
  } else if (mutationCount === 0) {
    lines.push('  none recorded')
  } else {
    for (const item of report.mutations.injected_system_prompts as any[]) {
      lines.push(`  injected system prompt: ${String(item?.kind ?? 'unknown')} (${fmtNum(num(item?.chars))} chars)`)
    }
    for (const item of report.mutations.style_mutations as any[]) {
      lines.push(`  style mutation: ${String(item?.kind ?? 'unknown')}`)
    }
  }
  for (const risk of report.mutations.content_risk as any[]) {
    lines.push(`  content risk: ${String(risk?.kind ?? 'unknown')}`)
  }

  if (report.verifier.receipts.length || report.verifier.repair_attempts > 0) {
    lines.push('')
    lines.push(bold('Verifier & repair ladder'))
    for (const receipt of report.verifier.receipts) {
      lines.push(`  ${receipt.passed ? 'pass' : 'FAIL'}  ${receipt.verifier_type}${receipt.claim_id ? ` ${muted(receipt.claim_id)}` : ''}  score ${receipt.score.toFixed(3)}`)
    }
    if (report.verifier.repair_attempts > 0) {
      lines.push(`  repair attempts ${report.verifier.repair_attempts} (${report.verifier.repair_status || 'unknown'})`)
    }
  }

  const stages = Object.entries(report.stage_timings_ms)
  if (stages.length) {
    lines.push('')
    lines.push(bold('Stage waterfall'))
    const widest = Math.max(...stages.map(([, ms]) => ms), 1)
    for (const [stage, ms] of stages.sort((a, b) => b[1] - a[1])) {
      const bar = '█'.repeat(Math.max(1, Math.round((ms / widest) * 24)))
      lines.push(`  ${stage.padEnd(26)} ${String(ms).padStart(7)}ms  ${plain ? bar : ui.theme.accent(bar)}`)
    }
  }

  lines.push('')
  lines.push(
    `${muted('Reconciled:')} attributed ${fmtUsd(report.reconciliation.attributed_usd)} of measured ${fmtUsd(report.reconciliation.measured_usd)} (unattributed ${fmtUsd(report.reconciliation.unattributed_usd)})`,
  )
  return lines
}

export default class Inspect extends BaseCommand {
  static description =
    'The full story of one request: cost movement (would-have-paid vs billed, savings by channel, provider discounts), typed per-layer token movement, cache truth (served / discounted / plan overlap), transcript mutations or the verbatim stamp, the verifier ladder, and the stage waterfall.'

  static examples = ['<%= config.bin %> inspect 1429', '<%= config.bin %> inspect 1429 --json', '<%= config.bin %> requests  # to find an id']

  static args = {
    'request-id': Args.string({ description: 'Request id (from `bytevion requests` or the dashboard)', required: true }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(Inspect)
    this.requireToken(flags)
    const id = args['request-id']
    const api = this.api(flags)
    const detail: any = await api.requestDetail(id)
    // The decision trace (receipts) is additive: an old server without the route still
    // renders the rest of the story.
    const trace: any = await api.decisionTrace(id).catch(() => ({}))
    const report = inspectJson(detail, trace)
    if (this.jsonEnabled()) return report
    for (const line of inspectLines(report)) this.log(line)
    return report
  }
}
