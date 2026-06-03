import { Args, Flags } from '@oclif/core'
import { randomUUID } from 'node:crypto'

import { BaseCommand } from '../../base'

export default class KeysCreate extends BaseCommand {
  static description = 'Create a new Byte API key. The secret is shown only once.'

  static args = {
    name: Args.string({ description: 'A label for the key (e.g. prod-chat)', required: true }),
  }

  static flags = {
    preset: Flags.string({
      description: 'Bind a default optimization preset to this key',
      options: ['balanced', 'max_savings', 'lowest_latency', 'reliability_first', 'manual'],
    }),
    'idempotency-key': Flags.string({
      description: 'Idempotency key so a retried create returns the same key instead of a duplicate (auto-generated if omitted)',
    }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(KeysCreate)
    this.requireToken(flags)
    const body: Record<string, unknown> = { name: args.name }
    if (flags.preset) body.preset = flags.preset
    // Mint a key per invocation so an interrupted/retried `keys create` is safe; callers
    // can pin one with --idempotency-key to dedupe across separate process runs.
    const idempotencyKey = flags['idempotency-key'] || randomUUID()
    const res: any = await this.api(flags).keysCreate(body, idempotencyKey)
    if (!this.jsonEnabled()) {
      this.log(`Created key "${res.record?.name}" (id ${res.record?.id}).`)
      this.log('')
      this.log(`  ${res.key}`)
      this.log('')
      this.log('Copy it now; it will not be shown again.')
    }
    return res
  }
}
