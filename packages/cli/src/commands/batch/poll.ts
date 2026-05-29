import { Args, Flags } from '@oclif/core'

import { BaseCommand } from '../../base'
import { sleep } from '../../lib/util'

const PENDING = new Set(['queued', 'running', 'processing', 'pending'])

export default class BatchPoll extends BaseCommand {
  static description = 'Show a batch job, optionally starting it and/or watching until it finishes.'

  static args = {
    id: Args.string({ description: 'Job id (see `byte batch list`)', required: true }),
  }

  static flags = {
    run: Flags.boolean({ description: 'Start the job before polling' }),
    watch: Flags.boolean({ description: 'Poll until the job leaves a pending state' }),
    interval: Flags.integer({ description: 'Seconds between polls when watching', default: 3 }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(BatchPoll)
    this.requireToken(flags)
    const api = this.api(flags)

    let job: any = flags.run ? (await api.batchRun(args.id) as any).job : (await api.batchGet(args.id) as any).job
    while (flags.watch && job && PENDING.has(String(job.status))) {
      // eslint-disable-next-line no-await-in-loop
      await sleep(Math.max(1, flags.interval) * 1000)
      // eslint-disable-next-line no-await-in-loop
      job = (await api.batchGet(args.id) as any).job
      if (!this.jsonEnabled()) this.log(`  status: ${job?.status}`)
    }

    if (this.jsonEnabled()) return job
    this.log(`Job ${args.id}: ${job?.status}`)
    if (job?.error_code) this.log(`Error: ${job.error_code}`)
    if (job?.result_content) {
      this.log('')
      this.log(job.result_content)
    }
    return job
  }
}
