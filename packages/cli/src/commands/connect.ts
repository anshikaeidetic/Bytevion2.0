import { Flags } from '@oclif/core'

import { BaseCommand } from '../base'
import { detectTools } from '../lib/detect'

export default class Connect extends BaseCommand {
  static description = 'Detect installed coding agents and wire every one Byte can auto-configure — in one shot.'

  static examples = [
    '<%= config.bin %> connect',
    '<%= config.bin %> connect --model byte-2-deepseek-v4-flash',
    '<%= config.bin %> connect --only opencode,codex',
  ]

  static flags = {
    model: Flags.string({ description: 'Model id (byte alias) to wire (default byte-default)' }),
    preset: Flags.string({
      description: 'Optimization preset to apply before wiring',
      options: ['maximum', 'balanced', 'max_savings', 'lowest_latency', 'reliability_first'],
    }),
    only: Flags.string({ description: 'Comma-separated subset of tool keys to wire' }),
    yes: Flags.boolean({ char: 'y', description: 'Skip confirmation prompts' }),
  }

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Connect)
    // A Byte key is what gets written into each tool's config, so require one up front.
    this.requireByteKey(flags)

    const only = flags.only ? new Set(flags.only.split(',').map((s) => s.trim()).filter(Boolean)) : null
    const detected = detectTools().filter((d) => d.installed && (!only || only.has(d.key)))
    const targets = detected.filter((d) => d.canAutoWrite)
    const manual = detected.filter((d) => !d.canAutoWrite).map((d) => d.key)

    if (!targets.length) {
      if (!this.jsonEnabled()) {
        this.log('No auto-configurable coding agents detected.')
        if (manual.length) this.log(`Installed but manual: ${manual.join(', ')} — run \`byte integrate <tool>\`.`)
        else this.log('Install one (e.g. opencode) or wire manually with `byte integrate --list`.')
      }
      return { wired: [], manual }
    }

    const wired: string[] = []
    for (const target of targets) {
      const argv = [
        target.key,
        '--write',
        '--yes',
        ...(flags.model ? ['--model', flags.model] : []),
        ...(flags.preset ? ['--preset', flags.preset] : []),
      ]
      // sequential keeps config writes + their backups ordered and surfaces the first failure clearly
      // eslint-disable-next-line no-await-in-loop
      await this.config.runCommand('integrate', argv)
      wired.push(target.key)
    }

    if (!this.jsonEnabled()) {
      this.log('')
      this.log(`Connected ${wired.length} tool(s): ${wired.join(', ')}.`)
      if (manual.length) this.log(`Manual setup needed for: ${manual.join(', ')} — run \`byte integrate <tool>\`.`)
      this.log('Export the Byte key in your shell (see `byte env`) and start coding.')
    }
    return { wired, manual }
  }
}
