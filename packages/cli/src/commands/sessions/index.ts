import { BaseCommand } from '../../base'
import { renderList } from '../../lib/list-helper'

export default class Sessions extends BaseCommand {
  static description = 'List active terminal sessions (CLI tokens) for the org.'

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Sessions)
    return renderList(
      {
        requireToken: () => this.requireToken(flags),
        api: () => this.api(flags),
        json: () => this.jsonEnabled(),
        log: (m) => this.log(m),
      },
      {
        fetch: (api) => api.sessions(),
        empty: 'No active CLI sessions.',
        headers: ['ID', 'Name', 'Scope', 'Prefix', 'Last used', 'Expires'],
        row: (s) => [s.id, s.name, s.scope, s.token_prefix, s.last_used_at ?? '-', s.expires_at ?? 'never'],
      },
    )
  }
}
