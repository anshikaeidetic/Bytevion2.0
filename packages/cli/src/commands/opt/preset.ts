import { Args } from '@oclif/core'

import { BaseCommand } from '../../base'

export default class OptPreset extends BaseCommand {
  static description = 'Apply an optimization preset for the whole org.'

  static args = {
    preset: Args.string({
      description: 'Preset to apply',
      required: true,
      options: ['balanced', 'max_savings', 'lowest_latency', 'reliability_first'],
    }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(OptPreset)
    this.requireToken(flags)
    const res = await this.api(flags).optPatch({ default_mode: args.preset })
    if (!this.jsonEnabled()) this.log(`Optimization preset set to "${args.preset}".`)
    return res
  }
}
