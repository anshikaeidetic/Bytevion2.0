import { Flags } from '@oclif/core'

import { BaseCommand } from '../../base'
import { listBatches, loadBatch } from '../../lib/batch-store'
import { renderList } from '../../lib/list-helper'
import { renderTable } from '../../lib/output'

export default class BatchList extends BaseCommand {
  static description = 'List recent batch jobs for the current org (or, with --saved, locally-saved resumable batches).'

  static flags = {
    saved: Flags.boolean({ description: 'List locally-saved batch names (from `byte batch submit --batch`) instead of org jobs' }),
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
        this.log('No saved batches. Submit one with `byte batch submit <file> --batch <name>`.')
        return rows
      }
      this.log(renderTable(['Batch', 'Jobs', 'Model', 'Updated'], rows.map((r) => [r.batch, String(r.jobs), r.model, r.updatedAt])))
      return rows
    }

    return renderList(
      {
        requireToken: () => this.requireToken(flags),
        api: () => this.api(flags),
        json: () => this.jsonEnabled(),
        log: (m) => this.log(m),
      },
      {
        fetch: (api) => api.batchList(),
        key: 'jobs',
        empty: 'No batch jobs yet. Submit one with `byte batch submit <file>`.',
        headers: ['Job ID', 'Status', 'Model', 'Created'],
        row: (j) => [j.id, j.status, j.model, j.created_at ?? '-'],
      },
    )
  }
}
