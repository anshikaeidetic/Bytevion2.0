import { Args, Flags } from '@oclif/core'

import { BaseCommand } from '../../base'

export default class McpRemove extends BaseCommand {
  static description = 'Remove a registered MCP server.'

  static examples = ['<%= config.bin %> mcp remove 12', '<%= config.bin %> mcp remove 12 --yes']

  static args = {
    id: Args.integer({ description: 'Server id (see `bytevion mcp list`)', required: true }),
  }

  static flags = {
    yes: Flags.boolean({ char: 'y', description: 'Skip the confirmation prompt' }),
    force: Flags.boolean({ char: 'f', description: 'Alias for --yes' }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(McpRemove)
    await this.requireToken(flags)

    // Removing a server detaches its tools from every model that referenced it, so confirm
    // first. Machines (--json / non-TTY) and an explicit --yes/--force skip the prompt.
    const ok = await this.confirmDestructive(`Remove MCP server ${args.id}? Models using its tools will lose them.`, flags)
    if (!ok) {
      if (!this.jsonEnabled()) this.log('Aborted. No changes made.')
      return { status: 'aborted', id: args.id }
    }

    await this.api(flags).mcpRemove(args.id)
    if (!this.jsonEnabled()) this.log(`Removed MCP server ${args.id}.`)
    return { status: 'removed', id: args.id }
  }
}
