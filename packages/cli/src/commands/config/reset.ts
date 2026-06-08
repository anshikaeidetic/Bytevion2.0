import { Flags } from '@oclif/core'

import { BaseCommand } from '../../base'
import { profileName, resetConfig } from '../../lib/config'

export default class ConfigReset extends BaseCommand {
  static description = 'Reset configuration to defaults. The existing config is backed up first, then reinitialized.'

  static examples = [
    '<%= config.bin %> config reset',
    '<%= config.bin %> config reset --profile staging',
    '<%= config.bin %> config reset --yes',
  ]

  static flags = {
    // The base `--profile` flag scopes which profile a normal command reads. Here it also
    // selects which profile to reset (omit to reset the whole config). The base flag is
    // inherited, so we do not redeclare it.
    yes: Flags.boolean({ char: 'y', description: 'Skip the confirmation prompt' }),
    force: Flags.boolean({ char: 'f', description: 'Alias for --yes' }),
  }

  async run(): Promise<unknown> {
    const { flags } = await this.parse(ConfigReset)
    // A profile passed via --profile/BYTE_PROFILE scopes the reset to that one profile;
    // otherwise the entire config is reinitialized. profileName() returns the resolved
    // active profile only when one was explicitly selected, so distinguish the two cases.
    const scoped = Boolean(flags.profile || process.env.BYTE_PROFILE)
    const profile = scoped ? profileName(flags.profile) : undefined

    const target = profile ? `profile "${profile}"` : 'your entire configuration'
    const ok = await this.confirmDestructive(`Reset ${target} to defaults? A timestamped backup is kept, and you may need to sign in again.`, flags)
    if (!ok) {
      if (!this.jsonEnabled()) this.log('Aborted. No changes made.')
      return { status: 'aborted', profile }
    }

    // resetConfig backs up the current file (never clobbers) then writes a blank default; it
    // returns the backup path so the user knows exactly where their old config went.
    const result = resetConfig(profile)
    const backup = typeof result === 'string' ? result : (result as any)?.backup
    if (!this.jsonEnabled()) {
      this.log(profile ? `Reset profile "${profile}" to defaults.` : 'Reset configuration to defaults.')
      if (backup) this.log(`Previous config backed up to ${backup}.`)
      this.log('Run `bytevion login` to sign in again.')
    }
    return { status: 'reset', profile, backup: backup ?? null }
  }
}
