import { Args, Flags } from '@oclif/core'

import { BaseCommand } from '../../base'
import { setByteKey } from '../../lib/credentials'

export default class KeysRotate extends BaseCommand {
  static description = 'Rotate a Byte API key: issue a new secret and invalidate the old one.'

  static args = {
    id: Args.integer({ description: 'Key id (see `byte keys list`)', required: true }),
  }

  static flags = {
    sync: Flags.boolean({ description: 'Save the new secret to this profile and re-apply it to all wired tools (`byte sync`)' }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(KeysRotate)
    this.requireToken(flags)
    const res: any = await this.api(flags).keysRotate(args.id)
    if (flags.sync && res?.key) {
      setByteKey(this.profileFrom(flags), String(res.key))
      await this.config.runCommand('sync', ['--yes'])
    }
    if (!this.jsonEnabled()) {
      this.log(`Rotated key ${args.id}. New secret (shown once):`)
      this.log('')
      this.log(`  ${res.key}`)
      this.log('')
      this.log(flags.sync ? 'Saved to this profile and re-synced all wired tools.' : 'Update any integration that used the old secret — or run `byte keys` then `byte sync`.')
    }
    return res
  }
}
