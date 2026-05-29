import { BaseCommand } from '../../base'
import { renderTable } from '../../lib/output'

export default class BatchList extends BaseCommand {
  static description = 'List recent batch jobs for the current org.'

  async run(): Promise<unknown> {
    const { flags } = await this.parse(BatchList)
    this.requireToken(flags)
    const res: any = await this.api(flags).batchList()
    const jobs: any[] = res.jobs ?? res ?? []
    if (this.jsonEnabled()) return jobs
    if (!jobs.length) {
      this.log('No batch jobs yet. Submit one with `byte batch submit <file>`.')
      return jobs
    }
    this.log(
      renderTable(
        ['Job ID', 'Status', 'Model', 'Created'],
        jobs.map((j) => [j.id, j.status, j.model, j.created_at ?? '-']),
      ),
    )
    return jobs
  }
}
