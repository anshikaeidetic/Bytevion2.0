import { Args } from '@oclif/core'

import { BaseCommand } from '../base'
import { fmtUsd } from '../lib/output'
import {
  confidenceLabel,
  effectivePricePerMtok,
  extractBilling,
  firstNum,
  fmtBcu,
  fmtPricePerMtok,
  savingsStatusLabel,
} from './bill'

const num = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) ? v : Number(v) || 0)
const pad = (s: string): string => s.padEnd(12)

// BV-020: the cache line used to print `tier=<cache.layer>` unconditionally, so it read
// "tier=hit" even on requests whose authoritative `cache_hit` field was false (with
// cache_savings_usd:0) — directly contradicting the `requests` view. The ACTUAL hit signal is the
// top-level `cache_hit` boolean (+ `cache_hit_type`), exactly as `requests` uses it. We reconcile
// the label from that: a real hit shows the hit type (or the consulted layer); a miss shows "miss"
// regardless of which layer was probed. `cache.layer` is demoted to a "probed:" suffix so the
// forensic detail is not lost but is never mistaken for a hit. Exported for unit tests.
export function cacheLabel(d: any): string {
  const cache = d?.cache ?? {}
  const hit = d?.cache_hit === true
  const probedLayer = typeof cache.layer === 'string' && cache.layer && cache.layer !== 'miss' ? cache.layer : undefined
  if (hit) {
    const type = d?.cache_hit_type ?? cache.hit_type ?? cache.layer ?? 'hit'
    return `hit (${String(type)})`
  }
  // A miss: say so plainly, and (only when one was recorded) note which layer was consulted.
  return probedLayer ? `miss (probed ${probedLayer})` : 'miss'
}

// The explicit shape `metrics --json` projects (BV-047). metrics and explain both fetched the same
// requestDetail and returned it RAW, so their --json outputs were byte-identical — the "two
// commands" contract was an illusion for scripting. metrics is the cost/latency/quality SUMMARY
// view, so its --json carries exactly that: the route, the BCU/bill rollup, the reconciled cache
// label, the headline savings, latency, and the verdict — NOT the per-layer signed-delta forensic
// block that `explain` owns. Exported for unit tests.
export interface MetricsJson {
  id: string | number | undefined
  model: string | null
  requested_model: string | null
  bcus: number
  bcu_fee_usd: number
  customer_bill_usd: number
  pass_through_usd: number
  effective_price_per_mtok: number
  savings_usd: number
  savings_pct: number
  savings_status: string | undefined
  confidence_state: string | undefined
  confidence_score: number | undefined
  baseline_policy_version: unknown
  raw_cost_usd: number
  byte_cost_usd: number
  tokens_in: number
  tokens_out: number
  cached_in_tokens: number
  latency_ms: number
  ttft_ms: number
  saved_ms: number
  cache_hit: boolean
  cache_label: string
  quality_gate_state: string | undefined
  dominance_status: string | undefined
}

export function metricsJson(d: any): MetricsJson {
  const cost = d?.cost ?? {}
  const tok = d?.tokens ?? {}
  const lat = d?.latency ?? {}
  const bill = extractBilling(d as Record<string, unknown>)
  const tokensTotal = num(tok.in) + num(tok.out) || num(d?.tokens_in) + num(d?.tokens_out)
  return {
    id: d?.id ?? d?.request_id,
    model: d?.routed_model ?? d?.selected_alias ?? null,
    requested_model: d?.requested_model ?? null,
    bcus: bill.bcuTotal,
    bcu_fee_usd: bill.bcuFeeUsd,
    customer_bill_usd: bill.customerBillUsd,
    pass_through_usd: bill.passThroughUsd,
    effective_price_per_mtok: bill.effectivePricePerMtok || effectivePricePerMtok(bill.customerBillUsd, tokensTotal),
    savings_usd: firstNum(cost.savings_usd, cost.byte_savings_usd, d?.savings_usd, d?.total_savings_usd),
    savings_pct: num(cost.savings_pct),
    savings_status: bill.savingsStatus,
    confidence_state: bill.confidenceState,
    confidence_score: bill.confidenceScore,
    baseline_policy_version: bill.baselinePolicyVersion,
    raw_cost_usd: num(cost.raw_usd),
    byte_cost_usd: num(cost.byte_usd),
    tokens_in: num(tok.in),
    tokens_out: num(tok.out),
    cached_in_tokens: num(tok.cached_in),
    latency_ms: num(lat.total_ms),
    ttft_ms: num(lat.ttft_ms),
    saved_ms: num(lat.saved_ms),
    cache_hit: d?.cache_hit === true,
    cache_label: cacheLabel(d),
    quality_gate_state: d?.quality_gate_state || undefined,
    dominance_status: d?.dominance_status || undefined,
  }
}

export default class Metrics extends BaseCommand {
  static description = 'Full cost / latency / quality breakdown for a single request.'

  static examples = ['<%= config.bin %> metrics 1429', '<%= config.bin %> requests  # to find an id']

  static args = {
    id: Args.string({ description: 'Request id (from the requests list or the dashboard)', required: true }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(Metrics)
    await this.requireToken(flags)
    const d: any = await this.api(flags).requestDetail(args.id)
    // BV-047: project the metrics-specific summary view rather than returning the raw detail (which
    // explain also returns), so the two commands' --json shapes are genuinely distinct.
    if (this.jsonEnabled()) return metricsJson(d)

    const cost = d.cost ?? {}
    const tok = d.tokens ?? {}
    const lat = d.latency ?? {}
    const routedFrom = d.requested_model && d.requested_model !== d.routed_model ? `  (routed from: ${d.requested_model})` : ''
    const layers = Array.isArray(d.layers) ? d.layers : []

    // The Wave-4 BCU / revenue ledger + confidence-labelled proof, read off the request_out-shaped
    // detail. Every field has a default, so an OLD server (none of these present) simply renders a
    // zero/neutral BCU line and the savings number keeps its existing place below.
    const bill = extractBilling(d as Record<string, unknown>)
    const tokensTotal = num(tok.in) + num(tok.out) || num(d.tokens_in) + num(d.tokens_out)
    // Prefer the server-computed effective_price_per_mtok; fall back to deriving it from the
    // customer bill + realized tokens (the contract formula) so an OLD server still shows a price.
    const pricePerMtok = bill.effectivePricePerMtok || effectivePricePerMtok(bill.customerBillUsd, tokensTotal)

    this.log('')
    this.log(`  ${pad('Model')}${d.routed_model ?? d.selected_alias ?? '-'}${routedFrom}`)
    // BCUs are the headline unit now: the metered BCU total + the BCU fee, then the full customer
    // bill (pass-through + BCU fee + premium + value-share) and the effective $/MTok.
    this.log(`  ${pad('BCUs')}${fmtBcu(bill.bcuTotal)}   fee ${fmtUsd(bill.bcuFeeUsd)}`)
    this.log(`  ${pad('Bill')}${fmtUsd(bill.customerBillUsd)}   · pass-through ${fmtUsd(bill.passThroughUsd)} · $/MTok ${fmtPricePerMtok(pricePerMtok, tokensTotal)}`)
    // Savings stays shown as a confidence-LABELLED proof number, never removed. The legacy
    // savings_usd-family value still drives the figure; the status + confidence qualify it.
    const savingsUsd = firstNum(cost.savings_usd, cost.byte_savings_usd, d.savings_usd, d.total_savings_usd)
    this.log(
      `  ${pad('Savings')}${fmtUsd(savingsUsd)} (${savingsStatusLabel(bill.savingsStatus)})   save ${num(cost.savings_pct).toFixed(1)}% · supplier ${fmtUsd(bill.byteSupplierCostUsd)}`,
    )
    this.log(`  ${pad('Confidence')}${confidenceLabel(bill.confidenceState, bill.confidenceScore)}   · baseline policy v${bill.baselinePolicyVersion}`)
    this.log(`  ${pad('Cost')}direct ${fmtUsd(cost.raw_usd)} → byte ${fmtUsd(cost.byte_usd)}`)
    this.log(`  ${pad('Tokens')}in ${num(tok.in)}  out ${num(tok.out)}${num(tok.cached_in) ? `   (cached in ${num(tok.cached_in)})` : ''}`)
    this.log(`  ${pad('Latency')}${num(lat.total_ms)}ms  · ttft ${num(lat.ttft_ms)}ms${num(lat.saved_ms) ? `  · saved ${num(lat.saved_ms)}ms` : ''}`)
    // BV-020: the cache label is reconciled from the authoritative cache_hit field, never from the
    // probed layer alone, so this never reads "hit" on a request the `requests` view shows as a miss.
    this.log(`  ${pad('Cache')}${cacheLabel(d)}  · quality=${d.quality_gate_state || 'n/a'}`)
    if (layers.length) this.log(`  ${pad('Layers')}${layers.map((l: any) => `${l.layer}(${fmtUsd(l.savings_usd)})`).join('  ')}`)
    this.log(`  ${pad('Verdict')}${d.dominance_status || '-'}`)
    this.log('')
    return metricsJson(d)
  }
}
