import { Args, Flags } from '@oclif/core'

import { BaseCommand } from '../../base'
import { interactive } from '../../lib/tty'
import * as ui from '../../lib/ui'

export default class ProvidersRemove extends BaseCommand {
  static description = 'Remove an upstream provider connection (and the models it imported).'

  static examples = [
    '<%= config.bin %> providers remove 12',
    '<%= config.bin %> providers remove 12 --yes',
  ]

  static args = {
    id: Args.integer({ description: 'Connection id (see `bytevion providers list`)', required: true }),
  }

  static flags = {
    yes: Flags.boolean({ char: 'y', description: 'Skip the confirmation prompt' }),
    force: Flags.boolean({ char: 'f', description: 'Alias for --yes' }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(ProvidersRemove)
    await this.requireToken(flags)

    // Confirm before a destructive delete. Machines (--json / non-TTY) and an explicit
    // --yes/--force skip the prompt; a declined prompt aborts without touching anything.
    const skip = flags.yes || flags.force || this.jsonEnabled() || !interactive()
    if (!skip) {
      const ok = await ui.confirm({ message: `Remove provider connection ${args.id} and its imported models?`, initialValue: false })
      if (!ok) {
        this.log('Aborted. No changes made.')
        return { status: 'aborted', id: args.id }
      }
    }

    await this.api(flags).providersRemove(args.id)
    if (!this.jsonEnabled()) this.log(`Removed provider connection ${args.id}.`)
    return { status: 'removed', id: args.id }
  }
}
