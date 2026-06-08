import { Args, Flags } from '@oclif/core'

import { BaseCommand } from '../../base'
import { loadBatch } from '../../lib/batch-store'
import { renderTable } from '../../lib/output'
import { sleep } from '../../lib/util'

const PENDING = new Set(['queued', 'running', 'processing', 'pending'])

export default class BatchPoll extends BaseCommand {
  static description = 'Show a batch job, optionally starting it and/or watching until it finishes. With --resume, poll every job in a saved batch.'

  static examples = [
    '<%= config.bin %> batch poll job_123 --watch',
    '<%= config.bin %> batch poll nightly --resume --watch',
  ]

  static args = {
    id: Args.string({ description: 'Job id (or a saved batch name with --resume)', required: true }),
  }

  static flags = {
    run: Flags.boolean({ description: 'Start the job(s) before polling' }),
    watch: Flags.boolean({ description: 'Poll until the job(s) leave a pending state' }),
    interval: Flags.integer({ description: 'Seconds between polls when watching', default: 3 }),
    resume: Flags.boolean({ description: 'Treat the argument as a saved batch name and poll every job id recorded for it' }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(BatchPoll)
    await this.requireToken(flags)
    const api = this.api(flags)

    if (flags.resume) {
      const record = loadBatch(args.id)
      if (!record || !record.jobIds.length) {
        return this.error(`No saved batch "${args.id}" with recorded jobs. See \`bytevion batch list\` or submit with --batch.`, { exit: 2 })
      }
      return this.resumeBatch(api, record.jobIds, flags)
    }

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

  // Poll a recorded set of job ids, optionally starting any that are not yet running, and
  // (with --watch) loop until none are pending. Each fetch is best-effort so one missing
  // job id never aborts the whole resume.
  private async resumeBatch(api: ReturnType<BatchPoll['api']>, jobIds: string[], flags: Record<string, any>): Promise<unknown> {
    if (flags.run) {
      for (const id of jobIds) {
        // eslint-disable-next-line no-await-in-loop
        await api.batchRun(id).catch(() => undefined)
      }
    }

    let jobs = await this.fetchAll(api, jobIds)
    while (flags.watch && jobs.some((j) => j && PENDING.has(String(j.status)))) {
      // eslint-disable-next-line no-await-in-loop
      await sleep(Math.max(1, flags.interval) * 1000)
      // eslint-disable-next-line no-await-in-loop
      jobs = await this.fetchAll(api, jobIds)
      if (!this.jsonEnabled()) {
        const pending = jobs.filter((j) => j && PENDING.has(String(j.status))).length
        this.log(`  ${jobs.length - pending}/${jobs.length} done`)
      }
    }

    if (this.jsonEnabled()) return jobs
    this.log(renderTable(['Job ID', 'Status', 'Error'], jobs.map((j, i) => [j?.id ?? jobIds[i], j?.status ?? 'unknown', j?.error_code ?? '-'])))
    return jobs
  }

  private async fetchAll(api: ReturnType<BatchPoll['api']>, jobIds: string[]): Promise<any[]> {
    const out: any[] = []
    for (const id of jobIds) {
      // eslint-disable-next-line no-await-in-loop
      const job = await api.batchGet(id).then((r: any) => r?.job).catch(() => undefined)
      out.push(job ?? { id, status: 'unknown' })
    }
    return out
  }
}
