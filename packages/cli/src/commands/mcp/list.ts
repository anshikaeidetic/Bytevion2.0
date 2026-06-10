import { BaseCommand } from '../../base'

export default class McpList extends BaseCommand {
  static description = 'List the MCP servers registered for this org.'

  async run(): Promise<unknown> {
    const { flags } = await this.parse(McpList)
    await this.requireToken(flags)
    const res: any = await this.api(flags).mcpServers()
    const servers: any[] = res.servers ?? []
    return this.runList(servers, {
      empty: 'No MCP servers registered. Add one with `bytevion mcp add <name> --url ...`.',
      head: ['ID', 'Name', 'URL', 'Transport', 'Enabled'],
      row: (s) => [String(s.id), s.name, s.url, s.transport, s.enabled ? 'yes' : 'no'],
    })
  }
}
