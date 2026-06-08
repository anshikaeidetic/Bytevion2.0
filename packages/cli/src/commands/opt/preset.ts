import { Args } from '@oclif/core'

import { BaseCommand } from '../../base'
import { PRESET_VALUES, presetCard } from '../../lib/presets'

export default class OptPreset extends BaseCommand {
  static description = 'Apply an optimization mode for the whole org (maximum, balanced, max_savings, lowest_latency, reliability_first).'

  static args = {
    preset: Args.string({
      description: 'Mode to apply',
      required: true,
      options: PRESET_VALUES,
    }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(OptPreset)
    await this.requireToken(flags)
    const res = await this.api(flags).optPatch({ default_mode: args.preset })
    if (!this.jsonEnabled()) {
      const card = presetCard(args.preset)
      this.log(`Optimization mode set to "${args.preset}".${card ? ` ${card.blurb}` : ''}`)
    }
    return res
  }
}
