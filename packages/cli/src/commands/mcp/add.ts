import { Args, Flags } from '@oclif/core'
import { randomUUID } from 'node:crypto'

import { BaseCommand } from '../../base'
import { ByteError } from '../../lib/errors'

// Parse the repeatable --header KEY:VALUE flags into a header map. BV-012: a header without a
// colon (a typo like `--header NoColonHeader`) used to be SILENTLY DROPPED, so a server could be
// registered with no auth and the user only discovered it on a later 401. We now throw a usage
// error naming the offending value. The split is on the FIRST colon so a value may itself contain
// colons (e.g. a URL or a `Bearer ...:...` token). A blank key (leading colon) is also rejected.
// Exported so the parsing/validation is unit-testable without a server.
export function parseHeaders(entries: string[] | undefined): Record<string, string> {
  const headers: Record<string, string> = {}
  for (const entry of entries ?? []) {
    const idx = entry.indexOf(':')
    if (idx < 0) {
      throw new ByteError(
        `Malformed --header "${entry}": expected KEY:VALUE (e.g. --header "Authorization:Bearer abc").`,
        'BYTE_MCP_HEADER_INVALID',
        2,
      )
    }
    const key = entry.slice(0, idx).trim()
    if (!key) {
      throw new ByteError(
        `Malformed --header "${entry}": the key before ':' is empty (e.g. --header "Authorization:Bearer abc").`,
        'BYTE_MCP_HEADER_INVALID',
        2,
      )
    }
    headers[key] = entry.slice(idx + 1).trim()
  }
  return headers
}

export default class McpAdd extends BaseCommand {
  static description = 'Register an MCP server for Byte to host; its tools become available to your models (namespaced mcp__<name>__*).'

  static examples = [
    '<%= config.bin %> mcp add filesystem --url https://mcp.example.com/rpc',
    '<%= config.bin %> mcp add filesystem --url https://mcp.example.com/rpc --header "Authorization:Bearer abc"',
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
    // BV-012: a malformed header now fails fast (usage error) instead of being dropped.
    const headers = parseHeaders(flags.header)
    const body: Record<string, unknown> = { name: args.name, url: flags.url, headers }
    if (flags.upsert) body.upsert = true
    const idempotencyKey = flags['idempotency-key'] || randomUUID()
    const res: any = await this.api(flags).mcpAdd(body, idempotencyKey)
    if (this.jsonEnabled()) return res
    const headerKeys = Object.keys(headers)
    // Echo the parsed header keys (never the values) so the user can confirm auth was actually
    // attached, closing the "registered with no auth" surprise from BV-012.
    const headerNote = headerKeys.length ? ` Headers: ${headerKeys.join(', ')}.` : ' No auth headers set.'
    this.log(`Registered MCP server "${res.name}" (id ${res.id}).${headerNote} Verify it with \`bytevion mcp test ${res.id}\`.`)
    return res
  }
}
