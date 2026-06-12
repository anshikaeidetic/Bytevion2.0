import { Flags } from '@oclif/core'

import { BaseCommand } from '../base'
import { fmtBucket, fmtNum, fmtUsd, num, pct, renderTable, sparkline } from '../lib/output'
import { effectivePricePerMtok, fmtBcu, fmtPricePerMtok } from './bill'

export default class Usage extends BaseCommand {
  static description = 'Show usage and savings over time for the current org.'

  static examples = [
    '<%= config.bin %> usage',
    '<%= config.bin %> usage --granularity hour --since 2026-06-01',
    '<%= config.bin %> usage --since 2026-06-01 --until 2026-06-08 --limit 7',
  ]

  static flags = {
    granularity: Flags.string({ description: 'Bucket size', options: ['day', 'hour'], default: 'day' }),
    since: Flags.string({ description: 'Only count usage at or after this ISO date/time (e.g. 2026-06-01)' }),
    until: Flags.string({ description: 'Only count usage strictly before this ISO date/time' }),
    limit: Flags.integer({ description: 'Cap the number of buckets returned (most recent first)', min: 1 }),
  }

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Usage)
    await this.requireToken(flags)
    // The since/until/limit window is forwarded so the server scopes the timeseries; the
    // bucket size still comes from --granularity. (api.usage() takes the options object.)
    const res: any = await this.api(flags).usage(flags.granularity, {
      since: flags.since,
      until: flags.until,
      limit: flags.limit,
    })
    if (this.jsonEnabled()) return res

    const points: any[] = res.series ?? res.points ?? (Array.isArray(res) ? res : [])
    if (!points.length) {
      this.log('No usage recorded yet. Send a request through your Byte key, then check back.')
      return res
    }

    const tokensOf = (p: any): number => num(p.tokens_in) + num(p.tokens_out)
    // BCUs are the headline unit now: read the per-bucket BCU total + customer bill defensively
    // (an OLD server omits them, so they fold to 0 and the column stays "0 BCU" / "$0.0000").
    const bcuOf = (p: any): number => num(p.bcu_total)
    const billOf = (p: any): number => num(p.customer_bill_usd)
    // Served = requests answered WITHOUT a provider call (the only honest "cached"); the
    // provider's own prompt-cache discounts ride their own column, never Byte savings.
    const servedOf = (p: any): number => num(p.served_from_cache ?? p.cached)
    const discountedOf = (p: any): number => num(p.provider_discounted)
    const discountUsdOf = (p: any): number => num(p.provider_cached_discount_usd)

    const rows = points.map((p) => [
      fmtBucket(p.timestamp ?? p.bucket ?? p.date),
      fmtNum(num(p.requests)),
      fmtNum(servedOf(p)),
      fmtNum(discountedOf(p)),
      fmtNum(tokensOf(p)),
      fmtBcu(bcuOf(p)),
      fmtUsd(billOf(p)),
      fmtUsd(num(p.savings_usd)),
    ])

    const totals = {
      requests: points.reduce((a, p) => a + num(p.requests), 0),
      served: points.reduce((a, p) => a + servedOf(p), 0),
      discounted: points.reduce((a, p) => a + discountedOf(p), 0),
      discountUsd: points.reduce((a, p) => a + discountUsdOf(p), 0),
      tokens: points.reduce((a, p) => a + tokensOf(p), 0),
      bcu: points.reduce((a, p) => a + bcuOf(p), 0),
      bill: points.reduce((a, p) => a + billOf(p), 0),
      cost: points.reduce((a, p) => a + num(p.cost_byte_usd ?? p.cost_usd), 0),
      savings: points.reduce((a, p) => a + num(p.savings_usd), 0),
      raw: points.reduce((a, p) => a + num(p.would_have_paid_usd ?? p.cost_raw_usd), 0),
    }
    rows.push([
      'Total',
      fmtNum(totals.requests),
      fmtNum(totals.served),
      fmtNum(totals.discounted),
      fmtNum(totals.tokens),
      fmtBcu(totals.bcu),
      fmtUsd(totals.bill),
      fmtUsd(totals.savings),
    ])

    this.log(renderTable(['Bucket', 'Requests', 'Served', 'Discounted', 'Tokens', 'BCUs', 'Bill', 'Savings'], rows))

    const plain = Boolean(process.env.NO_COLOR) || process.env.BYTE_PLAIN === '1'
    const spark = sparkline(points.map((p) => num(p.savings_usd)), plain)
    if (spark) this.log(`\nSavings trend  ${spark}`)

    const servedRate = totals.requests > 0 ? pct(totals.served / totals.requests) : null
    // The effective $/MTok over the window: total customer bill / total tokens. Guarded so a
    // zero-token window renders "-" (never NaN/Infinity), exactly like the per-request field.
    const pricePerMtok = effectivePricePerMtok(totals.bill, totals.tokens)
    this.log(
      `Billed ${fmtUsd(totals.bill)} for ${fmtBcu(totals.bcu)} · $/MTok ${fmtPricePerMtok(pricePerMtok, totals.tokens)}.`,
    )
    // The reconciliation footer: bill + savings = would-have-paid, with provider discounts
    // called out separately so they are never mistaken for Byte savings.
    const wouldHavePaid = totals.raw > 0 ? totals.raw : totals.cost + totals.savings
    this.log(
      `Billed ${fmtUsd(totals.cost)} + saved ${fmtUsd(totals.savings)} = would-have-paid ${fmtUsd(wouldHavePaid)}` +
        ` · provider cache discounts ${fmtUsd(totals.discountUsd)} (not Byte savings)` +
        `${servedRate ? ` · served from cache ${servedRate}` : ''}.`,
    )
    return res
  }
}
