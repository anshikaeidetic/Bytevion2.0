import { Flags } from '@oclif/core'

import { BaseCommand } from '../base'
import { detectShell, formatEnvBlock } from '../lib/shell'

export default class Env extends BaseCommand {
  static description = 'Print shell environment exports that point an SDK or tool at Byte.'

  static examples = [
    'eval "$(<%= config.bin %> env)"',
    '<%= config.bin %> env --sdk anthropic --shell powershell',
  ]

  static flags = {
    shell: Flags.string({ description: 'Shell syntax', options: ['bash', 'zsh', 'fish', 'powershell', 'cmd'] }),
    sdk: Flags.string({ description: 'Target SDK', options: ['openai', 'anthropic'], default: 'openai' }),
  }

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Env)
    const key = this.requireByteKey(flags)
    const base = this.baseUrlFrom(flags)
    const shell = detectShell(flags.shell)
    const vars: Array<[string, string]> =
      flags.sdk === 'anthropic'
        ? [
            ['ANTHROPIC_BASE_URL', base],
            ['ANTHROPIC_AUTH_TOKEN', key],
          ]
        : [
            ['OPENAI_BASE_URL', `${base}/v1`],
            ['OPENAI_API_KEY', key],
          ]
    if (!this.jsonEnabled()) this.log(formatEnvBlock(shell, vars))
    return { shell, sdk: flags.sdk, vars: Object.fromEntries(vars) }
  }
}
