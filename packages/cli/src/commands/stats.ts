import { BaseCommand } from '../base'
import { fmtUsd, pctFromPercent } from '../lib/output'
import { fmtBcu, fmtPricePerMtok, num, savingsStatusLabel, summaryRevenue } from './bill'

// The verified/sampled/estimated request counts as a one-line split, so the savings headline
// carries its proof breakdown. All-zero (OLD server) renders the explicit "0/0/0" so the
// labels are still discoverable rather than hidden.
function confidenceSplit(rev: ReturnType<typeof summaryRevenue>): string {
  const v = num(rev.verifiedSavingsRequests)
  const sa = num(rev.sampledSavingsRequests)
  const e = num(rev.estimatedSavingsRequests)
  return `${savingsStatusLabel('verified')} ${v} · ${savingsStatusLabel('sampled')} ${sa} · ${savingsStatusLabel('estimated')} ${e}`
}

// Pure render of the stats block (the command prints these lines verbatim), extracted so the
// percent/fallback contract is unit-testable without a server.
//
// C10: the dashboard emits `cache_hit_rate` ALREADY as a 0-100 percent, so it renders through
// pctFromPercent — the old line piped it through pct() (the ratio×100 formatter), turning a
// 43% hit rate into "4300.0%". The cache-stats fallback now reads the key that endpoint
// actually emits (`overall_hit_rate`, also 0-100); the old `hit_rate` fallback key never
// existed on the server, so it was dead and the fallback path always rendered "-".
//
// The Wave-4 revenue block + confidence split read defensively off the summary. An OLD
// server (no `revenue` block, no confidence split) renders zeros, so the BCU + bill lines
// appear but stay neutral while the legacy savings/cost lines are untouched.
export function statsLines(summary: Record<string, any> | undefined, cache: Record<string, any> | undefined): string[] {
  const s: any = summary ?? {}
  const c: any = cache ?? {}
  const rev = summaryRevenue(s)
  const total = num(s.total_requests ?? s.requests)
  const served = num(s.served_from_cache)
  const discounted = num(s.provider_discounted)
  return [
    `Requests:       ${s.total_requests ?? s.requests ?? '-'}`,
    // Served = answered WITHOUT a provider call (the only honest "cached"); the provider's
    // own prompt-cache discounts are their own line, never folded into Byte savings.
    `Served (cache): ${served}${total ? ` of ${total}` : ''}   hit rate ${pctFromPercent(s.cache_hit_rate ?? c.overall_hit_rate)}`,
    `Provider disc.: ${discounted} requests · ${fmtUsd(num(s.provider_cached_discount_usd))} (provider pricing, not Byte savings)`,
    // BCUs are the headline unit; the customer bill + effective $/MTok sit beside it.
    `BCUs:           ${fmtBcu(rev.bcuTotal)}   fee ${fmtUsd(rev.bcuFeeUsd)}`,
    `Customer bill:  ${fmtUsd(rev.customerBillUsd)}   · $/MTok ${fmtPricePerMtok(rev.effectivePricePerMtok)}`,
    `Gross / net:    ${fmtUsd(rev.grossBillingsUsd)} / ${fmtUsd(rev.netRevenueUsd)}`,
    // Savings is preserved as a confidence-labelled PROOF: the legacy value stays, qualified by
    // the verified/sampled/estimated split so a reader sees how much of it is a hard claim.
    `Total savings:  ${fmtUsd(s.savings_usd ?? s.total_savings_usd)}   (proof: ${confidenceSplit(rev)})`,
    `Cost (Byte):    ${fmtUsd(s.cost_byte_usd ?? s.cost_usd)}`,
    `Would have paid:${' '}${fmtUsd(num(s.would_have_paid_usd ?? s.cost_raw_usd))}   (= bill + savings)`,
  ]
}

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
    for (const line of statsLines(summary as Record<string, any>, cache as Record<string, any>)) this.log(line)
    return out
  }
}
