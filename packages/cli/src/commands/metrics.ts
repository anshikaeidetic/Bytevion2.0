import { Args } from '@oclif/core'

import { BaseCommand } from '../base'
import { fmtUsd } from '../lib/output'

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

    this.log('')
    this.log(`  ${pad('Model')}${d.routed_model ?? d.selected_alias ?? '-'}${routedFrom}`)
    this.log(`  ${pad('Cost')}direct ${fmtUsd(cost.raw_usd)} → byte ${fmtUsd(cost.byte_usd)}   save ${num(cost.savings_pct).toFixed(1)}%`)
    this.log(`  ${pad('Tokens')}in ${num(tok.in)}  out ${num(tok.out)}${num(tok.cached_in) ? `   (cached in ${num(tok.cached_in)})` : ''}`)
    this.log(`  ${pad('Latency')}${num(lat.total_ms)}ms  · ttft ${num(lat.ttft_ms)}ms${num(lat.saved_ms) ? `  · saved ${num(lat.saved_ms)}ms` : ''}`)
    this.log(`  ${pad('Cache')}tier=${cache.layer ?? 'miss'}  · quality=${d.quality_gate_state || 'n/a'}`)
    if (layers.length) this.log(`  ${pad('Layers')}${layers.map((l: any) => `${l.layer}(${fmtUsd(l.savings_usd)})`).join('  ')}`)
    this.log(`  ${pad('Verdict')}${d.dominance_status || '-'}`)
    this.log('')
    return d
  }
}
