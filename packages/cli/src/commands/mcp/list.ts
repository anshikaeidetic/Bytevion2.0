import { BaseCommand } from '../../base'
import { renderList } from '../../lib/list-helper'

export default class McpList extends BaseCommand {
  static description = 'List the MCP servers registered for this org.'

  async run(): Promise<unknown> {
    const { flags } = await this.parse(McpList)
    return renderList(
      {
        requireToken: () => this.requireToken(flags),
        api: () => this.api(flags),
        json: () => this.jsonEnabled(),
        log: (m) => this.log(m),
      },
      {
        fetch: (api) => api.mcpServers(),
        key: 'servers',
        rootFallback: false,
        empty: 'No MCP servers registered. Add one with `byte mcp add <name> --url ...`.',
        headers: ['ID', 'Name', 'URL', 'Transport', 'Enabled'],
        row: (s) => [String(s.id), s.name, s.url, s.transport, s.enabled ? 'yes' : 'no'],
      },
    )
  }
}
