import { Args, Flags } from '@oclif/core'

import { BaseCommand } from '../../base'

export default class ProvidersCompare extends BaseCommand {
  static description = 'Enable (or disable) direct-vs-Byte comparison on imported models. Run with --all so `bytevion compare` works out of the box.'

  static examples = [
    '<%= config.bin %> providers compare --all',
    '<%= config.bin %> providers compare byte-2-deepseek-v4-flash',
    '<%= config.bin %> providers compare byte-2-deepseek-v4-flash --off',
  ]

  static args = {
    alias: Args.string({ description: 'Model byte alias (omit when using --all)', required: false }),
  }

  static flags = {
    all: Flags.boolean({ description: 'Apply to every priced model in the org' }),
    off: Flags.boolean({ description: 'Disable comparison instead of enabling it' }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(ProvidersCompare)
    await this.requireToken(flags)
    const api = this.api(flags)
    const on = !flags.off

    const res: any = await api.modelsList()
    const list: any[] = Array.isArray(res) ? res : res?.models ?? []

    let targets: any[]
    if (flags.all) targets = list.filter((m) => m.pricing_status === 'verified' || m.input_price_per_million)
    else if (args.alias) targets = list.filter((m) => m.byte_alias === args.alias)
    else return this.error('Pass a model alias or --all. See `bytevion providers list`.', { exit: 2 })

    if (!targets.length) {
      return this.error(args.alias ? `No model with alias "${args.alias}".` : 'No priced models found to enable.', { exit: 2 })
    }

    for (const model of targets) {
      // sequential keeps ordering stable and surfaces the first failure clearly
      // eslint-disable-next-line no-await-in-loop
      await api.modelCompare(model.id, on)
    }

    const verb = on ? 'enabled' : 'disabled'
    const aliases = targets.map((m) => m.byte_alias)
    if (this.jsonEnabled()) return { compare: verb, models: aliases }
    this.log(`Comparison ${verb} on: ${aliases.join(', ')}`)
    if (on && targets.length < 2 && !flags.all) {
      this.log('Tip: `bytevion compare` (auto) needs 2+ models with comparison enabled - re-run with --all.')
    }
    return { compare: verb, models: aliases }
  }
}
