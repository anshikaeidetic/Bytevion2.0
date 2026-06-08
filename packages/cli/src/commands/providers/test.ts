import { Args } from '@oclif/core'

import { BaseCommand } from '../../base'

export default class ProvidersTest extends BaseCommand {
  static description = 'Verify a provider connection by re-fetching its model list.'

  static args = {
    id: Args.integer({ description: 'Connection id (see `bytevion providers list`)', required: true }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(ProvidersTest)
    await this.requireToken(flags)
    const res: any = await this.api(flags).providersTest(args.id)
    if (!this.jsonEnabled()) {
      const imported = res.imported ?? 0
      const updated = res.updated ?? 0
      this.log(`Connection ${args.id} reachable. Models imported: ${imported}, updated: ${updated}.`)
    }
    return res
  }
}
