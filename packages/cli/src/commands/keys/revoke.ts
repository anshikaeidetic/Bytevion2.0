import { Args, Flags } from '@oclif/core'

import { BaseCommand } from '../../base'

export default class KeysRevoke extends BaseCommand {
  static description = 'Revoke (delete) a Byte API key.'

  static examples = ['<%= config.bin %> keys revoke 12', '<%= config.bin %> keys revoke 12 --yes']

  static args = {
    id: Args.integer({ description: 'Key id (see `bytevion keys list`)', required: true }),
  }

  static flags = {
    yes: Flags.boolean({ char: 'y', description: 'Skip the confirmation prompt' }),
    force: Flags.boolean({ char: 'f', description: 'Alias for --yes' }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(KeysRevoke)
    await this.requireToken(flags)

    // Revoking a key breaks every integration still using it, so confirm first. Machines
    // (--json / non-TTY) and an explicit --yes/--force skip the prompt; a declined prompt
    // aborts without touching anything.
    const ok = await this.confirmDestructive(`Revoke key ${args.id}? Any tool still using it will stop working.`, flags)
    if (!ok) {
      if (!this.jsonEnabled()) this.log('Aborted. No changes made.')
      return { status: 'aborted', id: args.id }
    }

    const res = await this.api(flags).keysRevoke(args.id)
    if (!this.jsonEnabled()) this.log(`Revoked key ${args.id}.`)
    return res
  }
}
