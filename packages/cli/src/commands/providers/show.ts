import { Args } from '@oclif/core'

import { BaseCommand } from '../../base'
import { renderTable } from '../../lib/output'

export default class ProvidersShow extends BaseCommand {
  static description = 'Show one provider connection and the models it imported (alias → upstream model).'

  static examples = ['<%= config.bin %> providers show 12']

  static args = {
    id: Args.integer({ description: 'Connection id (see `bytevion providers list`)', required: true }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(ProvidersShow)
    this.requireToken(flags)
    const api = this.api(flags)

    const connRes: any = await api.providersList()
    const conns: any[] = connRes.connections ?? (Array.isArray(connRes) ? connRes : [])
    const connection = conns.find((c) => c.id === args.id)
    if (!connection) {
      return this.error(`No provider connection with id ${args.id}. See \`bytevion providers list\`.`, { exit: 2 })
    }

    const modelsRes: any = await api.modelsList()
    const allModels: any[] = Array.isArray(modelsRes) ? modelsRes : modelsRes?.models ?? []
    const models = allModels.filter((m) => m.connection_id === args.id)

    if (this.jsonEnabled()) return { connection, models }

    this.log(`Connection ${connection.id}: ${connection.label ?? '-'}`)
    this.log(`  Base URL:     ${connection.base_url ?? '-'}`)
    this.log(`  Gateway mode: ${connection.gateway_mode ?? '-'}`)
    this.log(`  Status:       ${connection.status ?? '-'}`)
    this.log('')
    if (!models.length) {
      this.log('No models imported for this connection yet. Run `bytevion providers test` or re-add with a working key.')
      return { connection, models }
    }
    this.log(
      renderTable(
        ['Alias', 'Model', 'Enabled'],
        models.map((m) => [m.byte_alias ?? '-', m.model_id ?? '-', m.enabled ? 'yes' : 'no']),
      ),
    )
    return { connection, models }
  }
}
