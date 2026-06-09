import { Args, Flags } from '@oclif/core'
import { randomUUID } from 'node:crypto'

import { BaseCommand } from '../../base'
import { keyPrefix, setByteKey } from '../../lib/credentials'
import { ByteError } from '../../lib/errors'
import { maskKey } from '../../lib/output'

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
    'show-secret': Flags.boolean({
      description: 'Include the full secret in --json output (redacted by default so it cannot leak into logs)',
    }),
    use: Flags.boolean({
      description: 'Activate the new key for this profile immediately (so the gateway uses it without a separate `keys use`)',
    }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(KeysCreate)
    await this.requireToken(flags)
    const body: Record<string, unknown> = { name: args.name }
    if (flags.preset) body.preset = flags.preset
    // Per-key layer toggles are stored as their own override object; the backend validates
    // the keys. They take effect when the key's mode does not lock layers (use --preset manual).
    if (flags.opt) body.optimization_overrides = parseOptOverrides(flags.opt)
    // Mint a key per invocation so an interrupted/retried `keys create` is safe; callers
    // can pin one with --idempotency-key to dedupe across separate process runs.
    const idempotencyKey = flags['idempotency-key'] || randomUUID()
    const res: any = await this.api(flags).keysCreate(body, idempotencyKey)

    // BV-013: a freshly created key was NOT active, so the gateway still reported "no Byte key"
    // and the output gave no hint to fix it. With --use we pin it as the active key right now
    // (we have the full secret in hand exactly once); without it we print the precise next step.
    const id = res.record?.id
    const activated = Boolean(flags.use) && this.activate(flags, res)

    if (!this.jsonEnabled()) {
      // The human, interactive path always shows the secret once: a person at a terminal
      // asked for it and it is never persisted to a log file.
      this.log(`Created key "${res.record?.name}" (id ${id ?? '-'}).`)
      this.log('')
      this.log(`  ${res.key}`)
      this.log('')
      this.log('Copy it now; it will not be shown again.')
      this.log('')
      if (activated) {
        this.log(`Activated for profile "${this.profileFrom(flags)}". The gateway will use it now.`)
      } else if (id !== undefined) {
        // The actionable hint the report asked for: how to make this key the one the gateway uses.
        this.log(`next: bytevion keys use ${id} --key <the secret above>   (or re-run with --use to activate now)`)
      }
      return res
    }
    // --json is commonly captured into files/CI logs, so redact the secret by default. The
    // caller can opt in with --show-secret (and gets a one-line stderr reminder that the
    // machine-readable output now contains a live key). The activation outcome rides along so a
    // script can see whether the key is now the active one.
    const redacted = this.redactSecret(res, Boolean(flags['show-secret']))
    if (redacted && typeof redacted === 'object') (redacted as Record<string, unknown>).activated = activated
    return redacted
  }

  // Pin the just-created key as the active key for the profile, using the full secret from the
  // create response (it is never retrievable again). Returns true on success. Best-effort: a
  // missing/odd response shape simply leaves the key inactive and the next-step hint is printed
  // instead, so --use can never crash the create it just succeeded at.
  private activate(flags: Record<string, any>, res: any): boolean {
    const secret = typeof res?.key === 'string' ? res.key.trim() : ''
    if (!secret) return false
    const profile = this.profileFrom(flags)
    // Store the same 24-char prefix the listing uses, derived from the secret, so `keys list`
    // can mark this key Primary by prefix match.
    setByteKey(profile, secret, keyPrefix(secret))
    return true
  }

  // Return a --json-safe copy of the create response. By default the live secret in `key`
  // is masked (and the masked form mirrored into `key_redacted`) so it cannot slip into a
  // log; with --show-secret the secret is left intact and a stderr note flags that.
  private redactSecret(res: any, showSecret: boolean): unknown {
    if (!res || typeof res !== 'object' || typeof res.key !== 'string') return res
    if (showSecret) {
      this.logToStderr('Note: --json output contains the live key secret. Handle it like a password.')
      return res
    }
    return { ...res, key: maskKey(res.key), key_redacted: true }
  }
}
