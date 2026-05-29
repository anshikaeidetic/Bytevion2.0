import { Args } from '@oclif/core'

import { BaseCommand } from '../../base'

export default class KeysRotate extends BaseCommand {
  static description = 'Rotate a Byte API key: issue a new secret and invalidate the old one.'

  static args = {
    id: Args.integer({ description: 'Key id (see `byte keys list`)', required: true }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(KeysRotate)
    this.requireToken(flags)
    const res: any = await this.api(flags).keysRotate(args.id)
    if (!this.jsonEnabled()) {
      this.log(`Rotated key ${args.id}. New secret (shown once):`)
      this.log('')
      this.log(`  ${res.key}`)
      this.log('')
      this.log('Update any integration that used the old secret (e.g. re-run `byte integrate`).')
    }
    return res
  }
}
