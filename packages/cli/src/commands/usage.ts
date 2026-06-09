import { Flags } from '@oclif/core'

import { BaseCommand } from '../base'
import { fmtBucket, fmtNum, fmtUsd, pct, renderTable, sparkline } from '../lib/output'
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

    const num = (v: unknown): number => {
      const n = typeof v === 'number' ? v : Number(v)
      return Number.isFinite(n) ? n : 0
    }
    const tokensOf = (p: any): number => num(p.tokens_in) + num(p.tokens_out)
    // BCUs are the headline unit now: read the per-bucket BCU total + customer bill defensively
    // (an OLD server omits them, so they fold to 0 and the column stays "0 BCU" / "$0.0000").
    const bcuOf = (p: any): number => num(p.bcu_total)
    const billOf = (p: any): number => num(p.customer_bill_usd)

    const rows = points.map((p) => [
      fmtBucket(p.timestamp ?? p.bucket ?? p.date),
      fmtNum(num(p.requests)),
      fmtNum(num(p.cached)),
      fmtNum(tokensOf(p)),
      fmtBcu(bcuOf(p)),
      fmtUsd(billOf(p)),
      fmtUsd(num(p.savings_usd)),
    ])

    const totals = {
      requests: points.reduce((a, p) => a + num(p.requests), 0),
      cached: points.reduce((a, p) => a + num(p.cached), 0),
      tokens: points.reduce((a, p) => a + tokensOf(p), 0),
      bcu: points.reduce((a, p) => a + bcuOf(p), 0),
      bill: points.reduce((a, p) => a + billOf(p), 0),
      cost: points.reduce((a, p) => a + num(p.cost_byte_usd ?? p.cost_usd), 0),
      savings: points.reduce((a, p) => a + num(p.savings_usd), 0),
      raw: points.reduce((a, p) => a + num(p.cost_raw_usd), 0),
    }
    rows.push([
      'Total',
      fmtNum(totals.requests),
      fmtNum(totals.cached),
      fmtNum(totals.tokens),
      fmtBcu(totals.bcu),
      fmtUsd(totals.bill),
      fmtUsd(totals.savings),
    ])

    this.log(renderTable(['Bucket', 'Requests', 'Cached', 'Tokens', 'BCUs', 'Bill', 'Savings'], rows))

    const plain = Boolean(process.env.NO_COLOR) || process.env.BYTE_PLAIN === '1'
    const spark = sparkline(points.map((p) => num(p.savings_usd)), plain)
    if (spark) this.log(`\nSavings trend  ${spark}`)

    const savedPct = totals.raw > 0 ? pct(totals.savings / totals.raw) : null
    const hitRate = totals.requests > 0 ? pct(totals.cached / totals.requests) : null
    // The effective $/MTok over the window: total customer bill / total tokens. Guarded so a
    // zero-token window renders "-" (never NaN/Infinity), exactly like the per-request field.
    const pricePerMtok = effectivePricePerMtok(totals.bill, totals.tokens)
    this.log(
      `Billed ${fmtUsd(totals.bill)} for ${fmtBcu(totals.bcu)} · $/MTok ${fmtPricePerMtok(pricePerMtok, totals.tokens)}.`,
    )
    this.log(
      `Saved ${fmtUsd(totals.savings)}${savedPct ? ` (${savedPct})` : ''} across ${fmtNum(totals.requests)} requests` +
        `${hitRate ? `, cache hit rate ${hitRate}` : ''}.`,
    )
    return res
  }
}
