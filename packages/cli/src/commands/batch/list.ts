import { Flags } from '@oclif/core'

import { BaseCommand } from '../../base'
import { listBatches, loadBatch } from '../../lib/batch-store'
import { renderTable } from '../../lib/output'

export default class BatchList extends BaseCommand {
  static description = 'List recent batch jobs for the current org (or, with --saved, locally-saved resumable batches).'

  static flags = {
    saved: Flags.boolean({ description: 'List locally-saved batch names (from `bytevion batch submit --batch`) instead of org jobs' }),
  }

  async run(): Promise<unknown> {
    const { flags } = await this.parse(BatchList)

    if (flags.saved) {
      const names = listBatches()
      const rows = names.map((n) => {
        const rec = loadBatch(n)
        return { batch: n, jobs: rec?.jobIds.length ?? 0, model: rec?.model ?? '-', updatedAt: rec?.updatedAt ?? '-' }
      })
      if (this.jsonEnabled()) return rows
      if (!rows.length) {
        this.log('No saved batches. Submit one with `bytevion batch submit <file> --batch <name>`.')
        return rows
      }
      this.log(renderTable(['Batch', 'Jobs', 'Model', 'Updated'], rows.map((r) => [r.batch, String(r.jobs), r.model, r.updatedAt])))
      return rows
    }

    await this.requireToken(flags)
    const res: any = await this.api(flags).batchList()
    const jobs: any[] = res.jobs ?? res ?? []
    if (this.jsonEnabled()) return jobs
    if (!jobs.length) {
      this.log('No batch jobs yet. Submit one with `bytevion batch submit <file>`.')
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
