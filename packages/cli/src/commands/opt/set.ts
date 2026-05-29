import { Args } from '@oclif/core'

import { BaseCommand } from '../../base'

export default class OptSet extends BaseCommand {
  static description = 'Toggle a single optimization layer on or off. See field names with `byte opt show --json`.'

  static examples = ['<%= config.bin %> opt set compression_enabled off', '<%= config.bin %> opt set response_cache_enabled on']

  static args = {
    flag: Args.string({ description: 'Optimization field name', required: true }),
    value: Args.string({ description: 'on or off', required: true, options: ['on', 'off', 'true', 'false'] }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(OptSet)
    this.requireToken(flags)
    const enabled = args.value === 'on' || args.value === 'true'
    const res = await this.api(flags).optPatch({ [args.flag]: enabled })
    if (!this.jsonEnabled()) this.log(`Set ${args.flag} = ${enabled}.`)
    return res
  }
}
