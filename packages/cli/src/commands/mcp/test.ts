import { Args } from '@oclif/core'

import { BaseCommand } from '../../base'
import { ByteError } from '../../lib/errors'

// One actionable failure line for `mcp test`. The endpoint now answers failures with a
// structured {code, detail} body (502 for an unreachable server, 400 for a reachable one
// that failed the protocol), which byteErrorFromResponse lifts into code + message. Old
// servers sent a bare code string, where code === message — render the code once, never
// twice. Exported for tests.
export function describeMcpTestFailure(id: number, err: ByteError): string {
  const reason = err.message && err.message !== err.code ? ` — ${err.message}` : ''
  return `MCP server ${id} test failed: ${err.code}${reason}`
}

export default class McpTest extends BaseCommand {
  static description = 'Verify a registered MCP server by listing the tools it exposes.'

  static args = {
    id: Args.integer({ description: 'Server id (see `bytevion mcp list`)', required: true }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(McpTest)
    await this.requireToken(flags)
    let res: any
    try {
      res = await this.api(flags).mcpTest(args.id)
    } catch (err) {
      // Surface the structured code + reason on its own line before the generic error
      // panel, so the user sees WHICH server check failed and what the transport said.
      // --json keeps the machine envelope from catch() as its only output.
      if (err instanceof ByteError && !this.jsonEnabled()) {
        this.logToStderr(describeMcpTestFailure(args.id, err))
      }
      throw err
    }
    if (this.jsonEnabled()) return res
    this.log(`MCP server ${args.id} reachable — ${res.tools} tool(s): ${(res.tool_names ?? []).join(', ')}`)
    return res
  }
}
