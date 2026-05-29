import { Flags } from '@oclif/core'

import { BaseCommand } from '../base'
import { fmtUsd, renderTable } from '../lib/output'

export default class Usage extends BaseCommand {
  static description = 'Show usage and savings over time for the current org.'

  static flags = {
    granularity: Flags.string({ description: 'Bucket size', options: ['day', 'hour'], default: 'day' }),
  }

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Usage)
    this.requireToken(flags)
    const res: any = await this.api(flags).usage(flags.granularity)
    if (this.jsonEnabled()) return res
    const points: any[] = res.series ?? res.points ?? (Array.isArray(res) ? res : [])
    if (!points.length) {
      this.log('No usage recorded yet.')
      return res
    }
    this.log(
      renderTable(
        ['Bucket', 'Requests', 'Tokens', 'Cost', 'Savings'],
        points.map((p) => [
          p.bucket ?? p.date ?? p.t ?? '-',
          p.requests ?? p.total_requests ?? '-',
          p.tokens ?? p.total_tokens ?? '-',
          fmtUsd(p.cost_usd ?? p.cost_byte_usd),
          fmtUsd(p.savings_usd),
        ]),
      ),
    )
    return res
  }
}
