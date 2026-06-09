import { BaseCommand } from '../../base'
import { renderTable } from '../../lib/output'

export default class Sessions extends BaseCommand {
  // BV-032: be explicit that this lists ONLY cli-scope sessions, so the count not matching the
  // dashboard's "Active sessions" (which includes web/browser sessions) is understood as a scope
  // filter, not a discrepancy.
  static description =
    'List active terminal sessions (CLI tokens) for the org. This lists CLI-scope sessions only; the dashboard "Active sessions" count also includes browser/web sessions, so the two counts can differ by design.'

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
    // BV-032: remind the reader this is CLI-scope only, so a smaller count than the dashboard's is
    // expected rather than alarming.
    this.log('')
    this.log('Note: CLI-scope sessions only. The dashboard "Active sessions" count also includes browser/web sessions.')
    return rows
  }
}
