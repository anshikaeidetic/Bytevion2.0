import { BaseCommand } from '../../base'
import { renderTable } from '../../lib/output'

export default class Sessions extends BaseCommand {
  static description = 'List active terminal sessions (CLI tokens) for the org.'

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Sessions)
    await this.requireToken(flags)
    const rows: any[] = await this.api(flags).sessions()
    if (this.jsonEnabled()) return rows
    if (!rows.length) {
      this.log('No active CLI sessions.')
      return rows
    }
    this.log(
      renderTable(
        ['ID', 'Name', 'Scope', 'Prefix', 'Last used', 'Expires'],
        rows.map((s) => [s.id, s.name, s.scope, s.token_prefix, s.last_used_at ?? '-', s.expires_at ?? 'never']),
      ),
    )
    return rows
  }
}
