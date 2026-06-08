import { Args, Flags } from '@oclif/core'

import { BaseCommand } from '../../base'
import { interactive } from '../../lib/tty'
import * as ui from '../../lib/ui'

export default class ProvidersRotate extends BaseCommand {
  static description = 'Replace the upstream API key on a provider connection (keeps imported models).'

  static args = {
    id: Args.integer({ description: 'Connection id (see `bytevion providers list`)', required: true }),
  }

  static flags = {
    'api-key': Flags.string({ description: 'New upstream provider API key', env: 'BYTE_PROVIDER_KEY' }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(ProvidersRotate)
    await this.requireToken(flags)
    let apiKey = flags['api-key']
    if (!apiKey && interactive() && !this.jsonEnabled()) {
      apiKey = await ui.password({ message: 'New upstream provider API key', validate: (v) => (v.trim() ? undefined : 'Required') })
    }
    if (!apiKey) return this.error('Missing --api-key.', { exit: 2 })
    const res: any = await this.api(flags).providersRotate(args.id, apiKey)
    if (!this.jsonEnabled()) this.log(`Rotated provider key on connection ${args.id} (now ****${res.secret_last4 ?? '????'}).`)
    return res
  }
}
