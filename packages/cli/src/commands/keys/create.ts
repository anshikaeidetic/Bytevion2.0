import { Args, Flags } from '@oclif/core'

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
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(KeysCreate)
    this.requireToken(flags)
    const body: Record<string, unknown> = { name: args.name }
    if (flags.preset) body.preset = flags.preset
    const res: any = await this.api(flags).keysCreate(body)
    if (!this.jsonEnabled()) {
      this.log(`Created key "${res.record?.name}" (id ${res.record?.id}).`)
      this.log('')
      this.log(`  ${res.key}`)
      this.log('')
      this.log('Copy it now — it will not be shown again.')
    }
    return res
  }
}
