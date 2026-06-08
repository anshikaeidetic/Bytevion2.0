import { Args } from '@oclif/core'

import { BaseCommand } from '../../base'
import { LOCKING_PRESET_VALUES } from '../../lib/presets'

export default class OptSet extends BaseCommand {
  static description = 'Toggle a single optimization layer on or off. See field names with `bytevion opt show --json`.'

  static examples = ['<%= config.bin %> opt set compression_enabled off', '<%= config.bin %> opt set response_cache_enabled on']

  static args = {
    flag: Args.string({ description: 'Optimization field name', required: true }),
    value: Args.string({ description: 'on or off', required: true, options: ['on', 'off', 'true', 'false'] }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(OptSet)
    await this.requireToken(flags)
    const enabled = args.value === 'on' || args.value === 'true'

    // Read the active mode first so we can warn when a locking preset will override this toggle.
    let activeMode: string | undefined
    if (!this.jsonEnabled()) {
      try {
        const current: any = await this.api(flags).optShow()
        const settings = current?.settings ?? current
        activeMode = typeof settings?.default_mode === 'string' ? settings.default_mode : undefined
      } catch {
        // Best-effort hint only; never block the toggle on the lookup.
      }
    }

    const res = await this.api(flags).optPatch({ [args.flag]: enabled })
    if (!this.jsonEnabled()) {
      this.log(`Set ${args.flag} = ${enabled}.`)
      if (activeMode && LOCKING_PRESET_VALUES.includes(activeMode)) {
        this.log(`  Note: mode "${activeMode}" controls layers automatically. Run \`bytevion opt preset manual\` first to control individual layers.`)
      }
    }
    return res
  }
}
