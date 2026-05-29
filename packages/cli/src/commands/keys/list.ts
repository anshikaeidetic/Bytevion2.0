import { BaseCommand } from '../../base'
import { renderTable } from '../../lib/output'

export default class KeysList extends BaseCommand {
  static description = 'List the Byte API keys for the current org.'

  async run(): Promise<unknown> {
    const { flags } = await this.parse(KeysList)
    this.requireToken(flags)
    const rows: any[] = await this.api(flags).keysList()
    if (this.jsonEnabled()) return rows
    if (!rows.length) {
      this.log('No keys yet. Create one with `byte keys create <name>`.')
      return rows
    }
    this.log(
      renderTable(
        ['ID', 'Name', 'Prefix', 'Preset', 'Active', 'Last used'],
        rows.map((k) => [k.id, k.name, k.key_prefix, k.preset ?? '-', k.active ? 'yes' : 'no', k.last_used_at ?? '-']),
      ),
    )
    return rows
  }
}
