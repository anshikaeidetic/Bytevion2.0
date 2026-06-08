import { Args } from '@oclif/core'

import { BaseCommand } from '../../base'
import { loadConfig, saveConfig } from '../../lib/config'
import { getToken } from '../../lib/credentials'
import { ByteError } from '../../lib/errors'

export default class ProfilesUse extends BaseCommand {
  static description = 'Switch the active profile without signing in again. The new profile keeps its own saved credentials.'

  // Accept the singular `profile use <name>` spelling too.
  static aliases = ['profile use']

  static examples = ['<%= config.bin %> profiles use staging', '<%= config.bin %> profile use default']

  static args = {
    name: Args.string({ description: 'Profile to make active (see `bytevion profiles list`)', required: true }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(ProfilesUse)
    const cfg = loadConfig()
    // Only switch to a profile that already exists; creating one here would silently mint a
    // blank, signed-out profile from a typo. Point the user at `login` to create a new one.
    if (!cfg.profiles || !cfg.profiles[args.name]) {
      const known = Object.keys(cfg.profiles ?? {}).join(', ') || '(none)'
      throw new ByteError(
        `Unknown profile "${args.name}". Known profiles: ${known}. Create one with \`bytevion login --profile ${args.name}\`.`,
        'BYTE_PROFILE_UNKNOWN',
        2,
      )
    }
    cfg.current_profile = args.name
    saveConfig(cfg)

    const signedIn = Boolean(getToken(args.name))
    if (!this.jsonEnabled()) {
      this.log(`Active profile is now "${args.name}".`)
      if (!signedIn) this.log(`That profile has no saved session. Run \`bytevion login --profile ${args.name}\` to sign in.`)
    }
    return { status: 'switched', profile: args.name, signed_in: signedIn }
  }
}
