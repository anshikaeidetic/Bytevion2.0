import { BaseCommand } from '../../base'
import { renderTable } from '../../lib/output'

export default class McpList extends BaseCommand {
  static description = 'List the MCP servers registered for this org.'

  async run(): Promise<unknown> {
    const { flags } = await this.parse(McpList)
    await this.requireToken(flags)
    const res: any = await this.api(flags).mcpServers()
    const servers: any[] = res.servers ?? []
    if (this.jsonEnabled()) return servers
    if (!servers.length) {
      this.log('No MCP servers registered. Add one with `bytevion mcp add <name> --url ...`.')
      return servers
    }
    this.log(renderTable(['ID', 'Name', 'URL', 'Transport', 'Enabled'], servers.map((s) => [String(s.id), s.name, s.url, s.transport, s.enabled ? 'yes' : 'no'])))
    return servers
  }
}
