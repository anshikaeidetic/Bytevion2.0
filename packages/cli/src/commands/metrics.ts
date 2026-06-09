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
    if (this.jsonEnabled()) return d

    const cost = d.cost ?? {}
    const tok = d.tokens ?? {}
    const lat = d.latency ?? {}
    const cache = d.cache ?? {}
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
    this.log(`  ${pad('Cache')}tier=${cache.layer ?? 'miss'}  · quality=${d.quality_gate_state || 'n/a'}`)
    if (layers.length) this.log(`  ${pad('Layers')}${layers.map((l: any) => `${l.layer}(${fmtUsd(l.savings_usd)})`).join('  ')}`)
    this.log(`  ${pad('Verdict')}${d.dominance_status || '-'}`)
    this.log('')
    return d
  }
}
