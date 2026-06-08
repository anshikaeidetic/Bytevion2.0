import { Args } from '@oclif/core'

import { BaseCommand } from '../../base'

export default class McpRemove extends BaseCommand {
  static description = 'Remove a registered MCP server.'

  static args = {
    id: Args.integer({ description: 'Server id (see `bytevion mcp list`)', required: true }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(McpRemove)
    this.requireToken(flags)
    await this.api(flags).mcpRemove(args.id)
    if (!this.jsonEnabled()) this.log(`Removed MCP server ${args.id}.`)
    return { status: 'removed', id: args.id }
  }
}
