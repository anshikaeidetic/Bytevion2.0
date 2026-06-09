import { BaseCommand } from '../base'
import { fmtUsd, pct } from '../lib/output'
import { fmtBcu, fmtPricePerMtok, num, savingsStatusLabel, summaryRevenue } from './bill'

export default class Stats extends BaseCommand {
  static description = 'Headline usage, billing (BCUs), and confidence-labelled savings summary for the current org.'

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Stats)
    await this.requireToken(flags)
    const api = this.api(flags)
    const [summary, cache] = await Promise.all([
      api.dashboard().catch(() => ({})),
      api.cacheStats().catch(() => ({})),
    ])
    const out = { summary, cache }
    if (this.jsonEnabled()) return out
    const s: any = summary
    const c: any = cache
    // The Wave-4 revenue block + confidence split, read defensively off the summary. An OLD
    // server (no `revenue` block, no confidence split) renders zeros, so the BCU + bill lines
    // appear but stay neutral while the legacy savings/cost lines are untouched below.
    const rev = summaryRevenue(s)
    this.log(`Requests:       ${s.total_requests ?? s.requests ?? '-'}`)
    this.log(`Cache hit rate: ${pct(s.cache_hit_rate ?? c.hit_rate)}`)
    // BCUs become the headline unit; the customer bill + effective $/MTok sit beside it.
    this.log(`BCUs:           ${fmtBcu(rev.bcuTotal)}   fee ${fmtUsd(rev.bcuFeeUsd)}`)
    this.log(`Customer bill:  ${fmtUsd(rev.customerBillUsd)}   · $/MTok ${fmtPricePerMtok(rev.effectivePricePerMtok)}`)
    this.log(`Gross / net:    ${fmtUsd(rev.grossBillingsUsd)} / ${fmtUsd(rev.netRevenueUsd)}`)
    // Savings is preserved as a confidence-labelled PROOF: the legacy value stays, qualified by
    // the verified/sampled/estimated split so a reader sees how much of it is a hard claim.
    this.log(`Total savings:  ${fmtUsd(s.savings_usd ?? s.total_savings_usd)}   (proof: ${this.confidenceSplit(rev)})`)
    this.log(`Cost (Byte):    ${fmtUsd(s.cost_byte_usd ?? s.cost_usd)}`)
    return out
  }

  // The verified/sampled/estimated request counts as a one-line split, so the savings headline
  // carries its proof breakdown. All-zero (OLD server) renders the explicit "0/0/0" so the
  // labels are still discoverable rather than hidden.
  private confidenceSplit(rev: ReturnType<typeof summaryRevenue>): string {
    const v = num(rev.verifiedSavingsRequests)
    const sa = num(rev.sampledSavingsRequests)
    const e = num(rev.estimatedSavingsRequests)
    return `${savingsStatusLabel('verified')} ${v} · ${savingsStatusLabel('sampled')} ${sa} · ${savingsStatusLabel('estimated')} ${e}`
  }
}
