import { Flags } from '@oclif/core'

import { BaseCommand } from '../base'
import { resolveActiveKeyContext } from '../lib/api'
import { formatProfileView, profileView } from '../lib/config'
import { getByteKey } from '../lib/credentials'
import { detectShell, formatEnvBlock } from '../lib/shell'

export default class Env extends BaseCommand {
  static description = 'Print shell environment exports that point an SDK or tool at Byte, plus the active config.'

  static examples = [
    'eval "$(<%= config.bin %> env)"',
    '<%= config.bin %> env --sdk anthropic --shell powershell',
    '<%= config.bin %> env --show',
  ]

  static flags = {
    shell: Flags.string({ description: 'Shell syntax', options: ['bash', 'zsh', 'fish', 'powershell', 'cmd'] }),
    sdk: Flags.string({ description: 'Target SDK', options: ['openai', 'anthropic'], default: 'openai' }),
    show: Flags.boolean({ description: 'Print only the human-readable active config (no shell exports)' }),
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

    // The readable summary of all active configs for the current key. Resolving the
    // preset/mode needs the control plane, so it is best-effort and never blocks the exports.
    const profile = this.profileFrom(flags)
    const dynamic = await resolveActiveKeyContext(this.api(flags), profile)
    // The summary's API line must match the base the exports point at (and the client uses),
    // not just the stored profile value, when --base-url / BYTE_BASE_URL is set (P1-02).
    const view = profileView(profile, key, dynamic, { base_url: base })

    if (!this.jsonEnabled()) {
      if (flags.show) {
        // --show: human-only output on stdout, no exports (nothing to eval).
        this.log(formatProfileView(view))
      } else {
        // Default: exports on stdout so `eval "$(bytevion env)"` stays clean; the summary
        // goes to stderr so it is visible in a terminal but never captured by the eval.
        this.log(formatEnvBlock(shell, vars))
        this.logToStderr('')
        this.logToStderr(formatProfileView(view))
      }
    }
    return { shell, sdk: flags.sdk, vars: Object.fromEntries(vars), config: view }
  }
}
