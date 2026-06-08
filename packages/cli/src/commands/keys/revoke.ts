import { Args } from '@oclif/core'

import { BaseCommand } from '../../base'

export default class KeysRevoke extends BaseCommand {
  static description = 'Revoke (delete) a Byte API key.'

  static args = {
    id: Args.integer({ description: 'Key id (see `bytevion keys list`)', required: true }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(KeysRevoke)
    this.requireToken(flags)
    const res = await this.api(flags).keysRevoke(args.id)
    if (!this.jsonEnabled()) this.log(`Revoked key ${args.id}.`)
    return res
  }
}
