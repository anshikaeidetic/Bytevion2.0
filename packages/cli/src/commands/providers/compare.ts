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
    if (flags.all) targets = list.filter((m) => m.pricing_status === 'verified')
    else if (args.alias) targets = list.filter((m) => m.byte_alias === args.alias)
    else return this.error('Pass a model alias or --all. See `bytevion providers list`.', { exit: 2 })

    if (!targets.length) {
      return this.error(args.alias ? `No model with alias "${args.alias}".` : 'No priced models found to enable.', { exit: 2 })
    }

    // Per-item so a single rejection (e.g. a model whose pricing flipped to pending between the
    // list and this call → 400 BYTE_MODEL_PRICE_PENDING) is reported, not fatal — `--all` used to
    // abort mid-loop on the first such model, leaving the rest in a half-applied state.
    const enabled: string[] = []
    const failed: string[] = []
    for (const model of targets) {
      // eslint-disable-next-line no-await-in-loop
      try {
        await api.modelCompare(model.id, on)
        enabled.push(model.byte_alias)
      } catch (err) {
        failed.push(`${model.byte_alias} (${err instanceof Error ? err.message : 'failed'})`)
      }
    }

    const verb = on ? 'enabled' : 'disabled'
    if (this.jsonEnabled()) return { compare: verb, models: enabled, failed }
    if (enabled.length) this.log(`Comparison ${verb} on: ${enabled.join(', ')}`)
    if (failed.length) this.warn(`Skipped ${failed.length} model${failed.length === 1 ? '' : 's'}: ${failed.join('; ')}`)
    if (on && enabled.length < 2 && !flags.all) {
      this.log('Tip: `bytevion compare` (auto) needs 2+ models with comparison enabled - re-run with --all.')
    }
    return { compare: verb, models: enabled, failed }
  }
}
