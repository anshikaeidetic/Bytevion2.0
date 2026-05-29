import { Args, Flags } from '@oclif/core'
import { readFileSync } from 'node:fs'

import { BaseCommand } from '../../base'
import { renderTable } from '../../lib/output'

interface JobSpec {
  model?: string
  messages: unknown[]
}

function normalizeSpec(item: any): JobSpec {
  if (Array.isArray(item)) return { messages: item }
  if (item && Array.isArray(item.messages)) return { model: item.model, messages: item.messages }
  throw new Error('Each job must be a messages array or an object with a "messages" array.')
}

function parseSpecs(raw: string): JobSpec[] {
  const trimmed = raw.trim()
  try {
    const data = JSON.parse(trimmed)
    if (Array.isArray(data) && data.length > 0 && data[0]?.role) return [{ messages: data }]
    if (Array.isArray(data)) return data.map(normalizeSpec)
    return [normalizeSpec(data)]
  } catch {
    // fall through to JSONL parsing
  }
  const specs: JobSpec[] = []
  for (const line of trimmed.split(/\r?\n/)) {
    const l = line.trim()
    if (l) specs.push(normalizeSpec(JSON.parse(l)))
  }
  return specs
}

export default class BatchSubmit extends BaseCommand {
  static description = 'Submit offline batch job(s) from a JSON/JSONL file (one conversation per job).'

  static examples = ['<%= config.bin %> batch submit jobs.jsonl --auto-start']

  static args = {
    file: Args.string({ description: 'Path to a .json or .jsonl file of jobs', required: true }),
  }

  static flags = {
    model: Flags.string({ description: 'Default model/alias for jobs that omit one' }),
    'auto-start': Flags.boolean({ description: 'Run jobs immediately after submitting' }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(BatchSubmit)
    this.requireToken(flags)
    let specs: JobSpec[]
    try {
      specs = parseSpecs(readFileSync(args.file, 'utf8'))
    } catch (err: any) {
      return this.error(`Invalid batch file: ${err?.message ?? err}`, { exit: 2 })
    }
    if (!specs.length) return this.error('No job specs found in file.', { exit: 2 })

    const api = this.api(flags)
    const created: any[] = []
    for (const spec of specs) {
      const body: Record<string, unknown> = { messages: spec.messages, auto_start: Boolean(flags['auto-start']) }
      if (spec.model || flags.model) body.model = spec.model || flags.model
      // sequential on purpose: keeps ordering stable and surfaces the first failure clearly
      // eslint-disable-next-line no-await-in-loop
      const res: any = await api.batchSubmit(body)
      created.push(res.job ?? res)
    }

    if (this.jsonEnabled()) return created
    this.log(renderTable(['Job ID', 'Status', 'Model'], created.map((j) => [j.id, j.status, j.model])))
    return created
  }
}
