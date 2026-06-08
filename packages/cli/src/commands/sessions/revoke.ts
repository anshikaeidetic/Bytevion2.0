import { Args } from '@oclif/core'

import { BaseCommand } from '../../base'

export default class SessionsRevoke extends BaseCommand {
  static description = 'Revoke a terminal session (CLI token) by id.'

  static args = {
    id: Args.string({ description: 'Session id (see `bytevion sessions`)', required: true }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(SessionsRevoke)
    this.requireToken(flags)
    const res = await this.api(flags).revokeSession(args.id)
    if (!this.jsonEnabled()) this.log(`Revoked session ${args.id}.`)
    return res
  }
}
