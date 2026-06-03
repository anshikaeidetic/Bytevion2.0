import { BaseCommand } from '../../base'
import { renderList } from '../../lib/list-helper'

export default class ProvidersList extends BaseCommand {
  static description = 'List upstream provider connections for the current org.'

  async run(): Promise<unknown> {
    const { flags } = await this.parse(ProvidersList)
    return renderList(
      {
        requireToken: () => this.requireToken(flags),
        api: () => this.api(flags),
        json: () => this.jsonEnabled(),
        log: (m) => this.log(m),
      },
      {
        fetch: (api) => api.providersList(),
        key: 'connections',
        empty: 'No provider connections yet. Add one with `byte providers add`.',
        headers: ['ID', 'Label', 'Status', 'Secret', 'Models'],
        row: (c) => [c.id, c.label, c.status ?? '-', c.secret_last4 ? `****${c.secret_last4}` : '-', c.model_count ?? c.models ?? '-'],
      },
    )
  }
}
