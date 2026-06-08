import { Flags } from '@oclif/core'

import { BaseCommand } from '../base'
import { fmtBucket, fmtNum, fmtUsd, pct, renderTable, sparkline } from '../lib/output'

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

    const rows = points.map((p) => [
      fmtBucket(p.timestamp ?? p.bucket ?? p.date),
      fmtNum(num(p.requests)),
      fmtNum(num(p.cached)),
      fmtNum(tokensOf(p)),
      fmtUsd(num(p.cost_byte_usd ?? p.cost_usd)),
      fmtUsd(num(p.savings_usd)),
    ])

    const totals = {
      requests: points.reduce((a, p) => a + num(p.requests), 0),
      cached: points.reduce((a, p) => a + num(p.cached), 0),
      tokens: points.reduce((a, p) => a + tokensOf(p), 0),
      cost: points.reduce((a, p) => a + num(p.cost_byte_usd ?? p.cost_usd), 0),
      savings: points.reduce((a, p) => a + num(p.savings_usd), 0),
      raw: points.reduce((a, p) => a + num(p.cost_raw_usd), 0),
    }
    rows.push(['Total', fmtNum(totals.requests), fmtNum(totals.cached), fmtNum(totals.tokens), fmtUsd(totals.cost), fmtUsd(totals.savings)])

    this.log(renderTable(['Bucket', 'Requests', 'Cached', 'Tokens', 'Cost', 'Savings'], rows))

    const plain = Boolean(process.env.NO_COLOR) || process.env.BYTE_PLAIN === '1'
    const spark = sparkline(points.map((p) => num(p.savings_usd)), plain)
    if (spark) this.log(`\nSavings trend  ${spark}`)

    const savedPct = totals.raw > 0 ? pct(totals.savings / totals.raw) : null
    const hitRate = totals.requests > 0 ? pct(totals.cached / totals.requests) : null
    this.log(
      `Saved ${fmtUsd(totals.savings)}${savedPct ? ` (${savedPct})` : ''} across ${fmtNum(totals.requests)} requests` +
        `${hitRate ? `, cache hit rate ${hitRate}` : ''}.`,
    )
    return res
  }
}
