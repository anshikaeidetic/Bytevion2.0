import { Args, Flags } from '@oclif/core'

import { BaseCommand } from '../../base'
import { setByteKey } from '../../lib/credentials'

export default class KeysRotate extends BaseCommand {
  static description = 'Rotate a Byte API key: issue a new secret and invalidate the old one.'

  static examples = [
    '<%= config.bin %> keys rotate 12',
    '<%= config.bin %> keys rotate 12 --sync',
    '<%= config.bin %> keys rotate 12 --preset maximum --sync',
  ]

  static args = {
    id: Args.integer({ description: 'Key id (see `bytevion keys list`)', required: true }),
  }

  static flags = {
    sync: Flags.boolean({ description: 'Save the new secret to this profile and re-apply it to all wired tools (`bytevion sync`)' }),
    preset: Flags.string({
      description: 'Rebind the new key to this optimization preset (carried by the rotate route)',
      options: ['maximum', 'balanced', 'max_savings', 'lowest_latency', 'reliability_first', 'manual'],
    }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(KeysRotate)
    this.requireToken(flags)
    const body: Record<string, unknown> = {}
    if (flags.preset) body.preset = flags.preset
    const res: any = await this.api(flags).keysRotate(args.id, body)
    if (flags.sync && res?.key) {
      // Store the new secret (and its derived prefix) so this profile and the Primary marker
      // track the rotated key, then re-apply it everywhere it is wired.
      setByteKey(this.profileFrom(flags), String(res.key))
      await this.config.runCommand('sync', ['--yes'])
    }
    if (!this.jsonEnabled()) {
      this.log(`Rotated key ${args.id}. New secret (shown once):`)
      this.log('')
      this.log(`  ${res.key}`)
      this.log('')
      this.log(flags.sync ? 'Saved to this profile and re-synced all wired tools.' : 'Update any integration that used the old secret, or run `bytevion keys use` then `bytevion sync`.')
    }
    return res
  }
}
