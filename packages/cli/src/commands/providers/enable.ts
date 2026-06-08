import { Args } from '@oclif/core'

import { BaseCommand } from '../../base'
import type { ByteApi } from '../../lib/api'
import { ByteError } from '../../lib/errors'

// Resolve a byte alias to its model record via the models listing. Throws a clear,
// remediation-carrying ByteError when the alias is unknown so enable/disable both fail the
// same way. Returns the matched model object (which carries the numeric id).
export async function resolveModelByAlias(api: ByteApi, alias: string): Promise<any> {
  const res: any = await api.modelsList()
  const models: any[] = Array.isArray(res) ? res : res?.models ?? []
  const match = models.find((m) => m?.byte_alias === alias)
  if (!match || typeof match.id !== 'number') {
    throw new ByteError(
      `No model with alias "${alias}". Run \`bytevion providers list\` or \`bytevion providers show <id>\` to see aliases.`,
      'BYTE_ALIAS_NOT_FOUND',
      4,
    )
  }
  return match
}

export default class ProvidersEnable extends BaseCommand {
  static description = 'Enable an imported model by its byte alias so the gateway can route to it.'

  static examples = ['<%= config.bin %> providers enable byte-2-deepseek-chat']

  static args = {
    alias: Args.string({ description: 'The byte alias (see `bytevion providers list`)', required: true }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(ProvidersEnable)
    await this.requireToken(flags)
    const api = this.api(flags)
    const model = await resolveModelByAlias(api, args.alias)
    const res: any = await api.modelSetEnabled(model.id, true)
    if (!this.jsonEnabled()) this.log(`Enabled "${args.alias}" (model ${model.id}). The gateway can now route to it.`)
    return res
  }
}
