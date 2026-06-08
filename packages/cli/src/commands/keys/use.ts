import { Args, Flags } from '@oclif/core'

import { BaseCommand } from '../../base'
import { keyPrefix, setByteKey } from '../../lib/credentials'
import { ByteError } from '../../lib/errors'

export default class KeysUse extends BaseCommand {
  static description = 'Set a key as the active (primary) key for this profile so this terminal uses it.'

  static examples = [
    '<%= config.bin %> keys use 12 --key byte_sk_live_...',
    'BYTE_API_KEY=byte_sk_live_... <%= config.bin %> keys use 12',
  ]

  static args = {
    id: Args.integer({ description: 'Key id (see `bytevion keys list`)', required: true }),
  }

  static flags = {
    // The full secret is shown only once at create/rotate and is never returned by the
    // listing, so switching to an existing key requires re-supplying it. BYTE_PROVIDER_KEY
    // is unrelated; we read BYTE_API_KEY as the env fallback to match the rest of the CLI.
    key: Flags.string({ description: 'The full key secret (byte_sk_live_...). Falls back to $BYTE_API_KEY.', env: 'BYTE_API_KEY' }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(KeysUse)
    await this.requireToken(flags)
    const api = this.api(flags)

    const rows: any[] = await api.keysList()
    const match = (Array.isArray(rows) ? rows : []).find((k) => k?.id === args.id)
    if (!match) {
      throw new ByteError(`No key with id ${args.id}. Run \`bytevion keys list\`.`, 'BYTE_KEY_NOT_FOUND', 4)
    }

    const secret = (flags.key || '').trim()
    if (!secret) {
      throw new ByteError(
        `The key secret is shown only once and cannot be retrieved. Pass it with --key (or $BYTE_API_KEY): \`bytevion keys use ${args.id} --key byte_sk_live_...\`. If you lost it, run \`bytevion keys rotate ${args.id} --sync\`.`,
        'BYTE_KEY_REQUIRED',
        4,
      )
    }
    // Guard against pinning a secret to the wrong row: the supplied secret's 24-char prefix
    // must match the listing's key_prefix for the requested id.
    if (match.key_prefix && keyPrefix(secret) !== match.key_prefix) {
      throw new ByteError(
        `That secret does not match key ${args.id} (${match.name ?? 'unnamed'}). Check the id with \`bytevion keys list\`.`,
        'BYTE_KEY_MISMATCH',
        2,
      )
    }

    const profile = this.profileFrom(flags)
    setByteKey(profile, secret, match.key_prefix)
    if (!this.jsonEnabled()) {
      const suffix = String(match.key_prefix ?? secret).slice(-4)
      this.log(`Active key for profile "${profile}" is now key ${args.id} (…${suffix}).`)
      this.log('Run `bytevion sync` to re-apply it to every wired tool.')
    }
    return { profile, id: args.id, key_prefix: match.key_prefix, name: match.name }
  }
}
