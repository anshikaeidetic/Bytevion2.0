import { Args, Flags } from '@oclif/core'
import { randomUUID } from 'node:crypto'

import { BaseCommand } from '../../base'
import { ByteError } from '../../lib/errors'

// Parse a single `key=on|off` token into a [key, boolean] pair. Accepts the common
// truthy/falsey spellings so `--opt routing=on,prefix_cache=off` is forgiving; anything
// else is a usage error (the backend would otherwise 400 on a malformed value).
function parseToggle(token: string): [string, boolean] {
  const [rawKey, rawVal] = token.split('=')
  const key = (rawKey ?? '').trim()
  const val = (rawVal ?? '').trim().toLowerCase()
  if (!key || rawVal === undefined) {
    throw new ByteError(`--opt expects key=on|off pairs, got "${token}".`, 'BYTE_OPT_OVERRIDE_INVALID', 2)
  }
  if (['on', 'true', '1', 'yes'].includes(val)) return [key, true]
  if (['off', 'false', '0', 'no'].includes(val)) return [key, false]
  throw new ByteError(`--opt value for "${key}" must be on or off, got "${rawVal}".`, 'BYTE_OPT_OVERRIDE_INVALID', 2)
}

// Build the optimization_overrides object from a comma-separated `--opt` string. The
// backend validates the layer keys against its schema, so the CLI only shapes the values.
export function parseOptOverrides(opt: string): Record<string, boolean> {
  const overrides: Record<string, boolean> = {}
  for (const token of opt.split(',')) {
    const trimmed = token.trim()
    if (!trimmed) continue
    const [key, value] = parseToggle(trimmed)
    overrides[key] = value
  }
  return overrides
}

export default class KeysCreate extends BaseCommand {
  static description = 'Create a new Byte API key. The secret is shown only once.'

  static examples = [
    '<%= config.bin %> keys create prod-chat --preset maximum',
    '<%= config.bin %> keys create edge --preset manual --opt "routing=on,prefix_cache=off"',
  ]

  static args = {
    name: Args.string({ description: 'A label for the key (e.g. prod-chat)', required: true }),
  }

  static flags = {
    preset: Flags.string({
      description: 'Bind a default optimization preset to this key',
      options: ['maximum', 'balanced', 'max_savings', 'lowest_latency', 'reliability_first', 'manual'],
    }),
    opt: Flags.string({
      description: 'Per-key layer overrides as key=on|off pairs, e.g. "routing=on,prefix_cache=off" (best with --preset manual)',
    }),
    'idempotency-key': Flags.string({
      description: 'Idempotency key so a retried create returns the same key instead of a duplicate (auto-generated if omitted)',
    }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(KeysCreate)
    this.requireToken(flags)
    const body: Record<string, unknown> = { name: args.name }
    if (flags.preset) body.preset = flags.preset
    // Per-key layer toggles are stored as their own override object; the backend validates
    // the keys. They take effect when the key's mode does not lock layers (use --preset manual).
    if (flags.opt) body.optimization_overrides = parseOptOverrides(flags.opt)
    // Mint a key per invocation so an interrupted/retried `keys create` is safe; callers
    // can pin one with --idempotency-key to dedupe across separate process runs.
    const idempotencyKey = flags['idempotency-key'] || randomUUID()
    const res: any = await this.api(flags).keysCreate(body, idempotencyKey)
    if (!this.jsonEnabled()) {
      this.log(`Created key "${res.record?.name}" (id ${res.record?.id}).`)
      this.log('')
      this.log(`  ${res.key}`)
      this.log('')
      this.log('Copy it now; it will not be shown again.')
    }
    return res
  }
}
