import { Args, Flags } from '@oclif/core'

import { BaseCommand } from '../../base'

export default class McpAdd extends BaseCommand {
  static description = 'Register an MCP server for Byte to host — its tools become available to your models (namespaced mcp__<name>__*).'

  static examples = ['<%= config.bin %> mcp add filesystem --url https://mcp.example.com/rpc']

  static args = {
    name: Args.string({ description: 'Short name (namespaces the tools)', required: true }),
  }

  static flags = {
    url: Flags.string({ description: 'MCP server URL (streamable HTTP)', required: true }),
    header: Flags.string({ description: 'Auth header as KEY:VALUE (repeatable)', multiple: true }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(McpAdd)
    this.requireToken(flags)
    const headers: Record<string, string> = {}
    for (const entry of flags.header ?? []) {
      const idx = entry.indexOf(':')
      if (idx > 0) headers[entry.slice(0, idx).trim()] = entry.slice(idx + 1).trim()
    }
    const res: any = await this.api(flags).mcpAdd({ name: args.name, url: flags.url, headers })
    if (this.jsonEnabled()) return res
    this.log(`Registered MCP server "${res.name}" (id ${res.id}). Verify it with \`byte mcp test ${res.id}\`.`)
    return res
  }
}
