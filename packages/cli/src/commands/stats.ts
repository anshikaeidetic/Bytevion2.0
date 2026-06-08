import { BaseCommand } from '../base'
import { fmtUsd, pct } from '../lib/output'

export default class Stats extends BaseCommand {
  static description = 'Headline usage and savings summary for the current org.'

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
    this.log(`Requests:       ${s.total_requests ?? s.requests ?? '-'}`)
    this.log(`Cache hit rate: ${pct(s.cache_hit_rate ?? c.hit_rate)}`)
    this.log(`Total savings:  ${fmtUsd(s.savings_usd ?? s.total_savings_usd)}`)
    this.log(`Cost (Byte):    ${fmtUsd(s.cost_byte_usd ?? s.cost_usd)}`)
    return out
  }
}
