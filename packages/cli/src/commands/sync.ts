import { Flags } from '@oclif/core'

import { BaseCommand } from '../base'
import { getWiring, setSelectedModel } from '../lib/wiring'

export default class Sync extends BaseCommand {
  static description = 'Re-apply your current Byte key/model to every wired coding agent (run after rotating a key or switching model).'

  static examples = ['<%= config.bin %> sync', '<%= config.bin %> sync --model byte-2-deepseek-v4-flash']

  static flags = {
    model: Flags.string({ description: 'Model to wire (default: the last wired model, or auto)' }),
    all: Flags.boolean({ description: 'Re-apply to every wired tool (this is the default)' }),
    yes: Flags.boolean({ char: 'y', description: 'Skip confirmation prompts' }),
  }

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Sync)
    this.requireByteKey(flags)
    const profile = this.profileFrom(flags)
    const wiring = getWiring(profile)
    const tools = wiring.tools || []
    if (!tools.length) {
      if (!this.jsonEnabled()) this.log(`No wired tools yet. Run \`${this.config.bin} connect\` first.`)
      return { synced: [] }
    }
    const model = flags.model || wiring.model || 'auto'
    if (flags.model) setSelectedModel(profile, flags.model)

    const synced: string[] = []
    for (const key of tools) {
      const argv = [key, '--write', '--yes', ...(model ? ['--model', model] : [])]
      // eslint-disable-next-line no-await-in-loop
      await this.config.runCommand('integrate', argv)
      synced.push(key)
    }
    if (!this.jsonEnabled()) this.log(`Synced ${synced.length} tool(s): ${synced.join(', ')}.`)
    return { synced, model }
  }
}
