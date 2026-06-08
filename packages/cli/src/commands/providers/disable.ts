import { Args } from '@oclif/core'

import { BaseCommand } from '../../base'
import { resolveModelByAlias } from './enable'

export default class ProvidersDisable extends BaseCommand {
  static description = 'Disable an imported model by its byte alias so the gateway stops routing to it.'

  static examples = ['<%= config.bin %> providers disable byte-2-deepseek-reasoner']

  static args = {
    alias: Args.string({ description: 'The byte alias (see `bytevion providers list`)', required: true }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(ProvidersDisable)
    await this.requireToken(flags)
    const api = this.api(flags)
    // Same alias resolution as `providers enable`, so an unknown alias fails identically.
    const model = await resolveModelByAlias(api, args.alias)
    const res: any = await api.modelSetEnabled(model.id, false)
    if (!this.jsonEnabled()) this.log(`Disabled "${args.alias}" (model ${model.id}). The gateway will no longer route to it.`)
    return res
  }
}
