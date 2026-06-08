import { Args, Flags } from '@oclif/core'
import { randomUUID } from 'node:crypto'

import { BaseCommand } from '../../base'

export default class McpAdd extends BaseCommand {
  static description = 'Register an MCP server for Byte to host; its tools become available to your models (namespaced mcp__<name>__*).'

  static examples = [
    '<%= config.bin %> mcp add filesystem --url https://mcp.example.com/rpc',
    '<%= config.bin %> mcp add filesystem --url https://mcp.example.com/rpc --upsert',
  ]

  static args = {
    name: Args.string({ description: 'Short name (namespaces the tools)', required: true }),
  }

  static flags = {
    url: Flags.string({ description: 'MCP server URL (streamable HTTP)', required: true }),
    header: Flags.string({ description: 'Auth header as KEY:VALUE (repeatable)', multiple: true }),
    upsert: Flags.boolean({ description: 'Update the server with this name in place instead of creating a duplicate' }),
    'idempotency-key': Flags.string({
      description: 'Idempotency key so a retried add does not register a duplicate server (auto-generated if omitted)',
    }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(McpAdd)
    await this.requireToken(flags)
    const headers: Record<string, string> = {}
    for (const entry of flags.header ?? []) {
      const idx = entry.indexOf(':')
      if (idx > 0) headers[entry.slice(0, idx).trim()] = entry.slice(idx + 1).trim()
    }
    const body: Record<string, unknown> = { name: args.name, url: flags.url, headers }
    if (flags.upsert) body.upsert = true
    const idempotencyKey = flags['idempotency-key'] || randomUUID()
    const res: any = await this.api(flags).mcpAdd(body, idempotencyKey)
    if (this.jsonEnabled()) return res
    this.log(`Registered MCP server "${res.name}" (id ${res.id}). Verify it with \`bytevion mcp test ${res.id}\`.`)
    return res
  }
}
