import { BaseCommand } from '../../base'
import { renderList } from '../../lib/list-helper'

export default class KeysList extends BaseCommand {
  static description = 'List the Byte API keys for the current org.'

  async run(): Promise<unknown> {
    const { flags } = await this.parse(KeysList)
    return renderList(
      {
        requireToken: () => this.requireToken(flags),
        api: () => this.api(flags),
        json: () => this.jsonEnabled(),
        log: (m) => this.log(m),
      },
      {
        fetch: (api) => api.keysList(),
        empty: 'No keys yet. Create one with `byte keys create <name>`.',
        headers: ['ID', 'Name', 'Prefix', 'Preset', 'Active', 'Last used'],
        row: (k) => [k.id, k.name, k.key_prefix, k.preset ?? '-', k.active ? 'yes' : 'no', k.last_used_at ?? '-'],
      },
    )
  }
}
