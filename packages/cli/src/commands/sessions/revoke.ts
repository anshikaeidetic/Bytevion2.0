import { Args, Flags } from '@oclif/core'

import { BaseCommand } from '../../base'

export default class SessionsRevoke extends BaseCommand {
  static description = 'Revoke a terminal session (CLI token) by id.'

  static examples = ['<%= config.bin %> sessions revoke sess_abc123', '<%= config.bin %> sessions revoke sess_abc123 --yes']

  static args = {
    id: Args.string({ description: 'Session id (see `bytevion sessions`)', required: true }),
  }

  static flags = {
    yes: Flags.boolean({ char: 'y', description: 'Skip the confirmation prompt' }),
    force: Flags.boolean({ char: 'f', description: 'Alias for --yes' }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(SessionsRevoke)
    await this.requireToken(flags)

    // Revoking a session signs out that terminal immediately, so confirm first. Machines
    // (--json / non-TTY) and an explicit --yes/--force skip the prompt.
    const ok = await this.confirmDestructive(`Revoke session ${args.id}? That terminal will be signed out.`, flags)
    if (!ok) {
      if (!this.jsonEnabled()) this.log('Aborted. No changes made.')
      return { status: 'aborted', id: args.id }
    }

    const res = await this.api(flags).revokeSession(args.id)
    if (!this.jsonEnabled()) this.log(`Revoked session ${args.id}.`)
    return res
  }
}
