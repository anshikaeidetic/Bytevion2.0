import { Args } from '@oclif/core'

import { BaseCommand } from '../../base'

export default class McpTest extends BaseCommand {
  static description = 'Verify a registered MCP server by listing the tools it exposes.'

  static args = {
    id: Args.integer({ description: 'Server id (see `bytevion mcp list`)', required: true }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(McpTest)
    await this.requireToken(flags)
    const res: any = await this.api(flags).mcpTest(args.id)
    if (this.jsonEnabled()) return res
    this.log(`MCP server ${args.id} reachable — ${res.tools} tool(s): ${(res.tool_names ?? []).join(', ')}`)
    return res
  }
}
