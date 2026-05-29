import { Flags } from '@oclif/core'

import { BaseCommand } from '../../base'
import { promptHidden } from '../../lib/util'

export default class ProvidersAdd extends BaseCommand {
  static description = 'Add an upstream provider key (BYOK). Byte stores it encrypted and can auto-import models.'

  static examples = ['<%= config.bin %> providers add', '<%= config.bin %> providers add --api-key sk-... --label "OpenAI prod"']

  static flags = {
    'api-key': Flags.string({ description: 'Upstream provider API key', env: 'BYTE_PROVIDER_KEY' }),
    mode: Flags.string({ description: 'Gateway mode for this provider', default: 'byte_auto' }),
    label: Flags.string({ description: 'A label for this connection' }),
    'no-fetch': Flags.boolean({ description: 'Skip auto-importing the provider model list' }),
  }

  async run(): Promise<unknown> {
    const { flags } = await this.parse(ProvidersAdd)
    this.requireToken(flags)
    let apiKey = flags['api-key']
    if (!apiKey) apiKey = await promptHidden('Upstream provider API key: ')
    if (!apiKey) return this.error('A provider API key is required.', { exit: 2 })

    const body: Record<string, unknown> = {
      api_key: apiKey,
      gateway_mode: flags.mode,
      auto_fetch: !flags['no-fetch'],
    }
    if (flags.label) body.label = flags.label

    const res: any = await this.api(flags).providersAdd(body)
    if (!this.jsonEnabled()) {
      const id = res.id ?? res.connection?.id
      const imported = res.fetch_result?.imported ?? res.imported ?? 0
      this.log(`Provider connection added (id ${id}). Models imported: ${imported}.`)
      this.log('Next: `byte keys create <name>` then `byte integrate <harness>`.')
    }
    return res
  }
}
