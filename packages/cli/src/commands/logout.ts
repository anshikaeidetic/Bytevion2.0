import { Flags } from '@oclif/core'

import { BaseCommand } from '../base'
import { clearCredentials, getToken } from '../lib/credentials'
import { ByteError } from '../lib/errors'

export default class Logout extends BaseCommand {
  static description = 'Sign out of this terminal and revoke the stored session token.'

  static examples = ['<%= config.bin %> logout', '<%= config.bin %> logout --all', '<%= config.bin %> logout --force']

  static flags = {
    force: Flags.boolean({ description: 'Clear local credentials even if the server revoke fails' }),
    all: Flags.boolean({ description: 'Revoke every active session for this account, not just this terminal' }),
    yes: Flags.boolean({ char: 'y', description: 'Skip the confirmation prompt (only the --all path prompts)' }),
  }

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Logout)
    const profile = this.profileFrom(flags)

    // Nothing stored: a no-op success, same as today.
    if (!getToken(profile)) {
      if (!this.jsonEnabled()) this.log(`Signed out of profile "${profile}".`)
      return { status: 'signed_out', profile, revoked: 'none' }
    }

    // `--all` signs out every other terminal too, so confirm that wide blast radius. Plain
    // logout only affects this terminal (expected), so it never prompts. Machines (--json /
    // non-TTY) and an explicit --yes/--force skip the prompt.
    if (flags.all) {
      const ok = await this.confirmDestructive('Revoke every active session for this account? All your other signed-in terminals will be logged out.', flags)
      if (!ok) {
        if (!this.jsonEnabled()) this.log('Aborted. No changes made.')
        return { status: 'aborted', profile }
      }
    }

    const api = this.api(flags)
    let revokedAll = 0
    try {
      if (flags.all) {
        // Revoke every session, then this token, so no credential survives anywhere.
        const sessions: any[] = await api.sessions()
        for (const s of sessions) {
          if (s?.id !== undefined && s?.id !== null) {
            await api.revokeSession(String(s.id))
            revokedAll++
          }
        }
      }
      await api.cliLogout()
    } catch (err) {
      // never-worse: a failed revoke keeps the local credentials and surfaces the real
      // error so the user knows the session may still be live. --force overrides this and
      // clears locally anyway (useful when the server is unreachable).
      if (!flags.force) {
        if (err instanceof ByteError) throw err
        throw new ByteError(
          `Could not revoke the session: ${err instanceof Error ? err.message : String(err)}`,
          'BYTE_LOGOUT_FAILED',
          6,
        )
      }
      clearCredentials(profile)
      if (!this.jsonEnabled()) {
        this.logToStderr('Server revoke failed; cleared local credentials anyway (--force).')
        this.log(`Signed out of profile "${profile}".`)
      }
      return { status: 'signed_out', profile, revoked: 'local_only', forced: true }
    }

    clearCredentials(profile)
    if (!this.jsonEnabled()) this.log(`Signed out of profile "${profile}".`)
    return { status: 'signed_out', profile, revoked: flags.all ? 'all' : 'current', sessions_revoked: flags.all ? revokedAll : undefined }
  }
}
