import { Args, Flags } from '@oclif/core'

import { BaseCommand } from '../../base'
import { setByteKey } from '../../lib/credentials'
import { maskKey } from '../../lib/output'

// One tool's reconcile outcome as `bytevion sync` reports it. Mirrors SyncRow in sync.ts
// (kept loose so a sync that grows fields never breaks rotate's failure summary).
interface SyncRow {
  target: string
  drift?: string
  verified?: boolean
  reason?: string
}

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
    'show-secret': Flags.boolean({
      description: 'Include the full secret in --json output (redacted by default so it cannot leak into logs)',
    }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(KeysRotate)
    await this.requireToken(flags)
    const body: Record<string, unknown> = {}
    if (flags.preset) body.preset = flags.preset
    const res: any = await this.api(flags).keysRotate(args.id, body)

    // Per-tool sync failures, captured so rotate can surface exactly which wired tools did
    // not pick up the new secret (instead of a blanket "re-synced everything").
    let syncFailures: SyncRow[] = []
    if (flags.sync && res?.key) {
      // Store the new secret (and its derived prefix) so this profile and the Primary marker
      // track the rotated key, then re-apply it everywhere it is wired.
      setByteKey(this.profileFrom(flags), String(res.key))
      const syncResult: any = await this.config.runCommand('sync', ['--yes'])
      syncFailures = collectSyncFailures(syncResult)
    }

    if (!this.jsonEnabled()) {
      this.log(`Rotated key ${args.id}. New secret (shown once):`)
      this.log('')
      this.log(`  ${res.key}`)
      this.log('')
      if (!flags.sync) {
        this.log('Update any integration that used the old secret, or run `bytevion keys use` then `bytevion sync`.')
      } else if (syncFailures.length === 0) {
        this.log('Saved to this profile and re-synced all wired tools.')
      } else {
        // Report each tool that did NOT take the new key, with the reason, so the user knows
        // exactly what still points at the revoked secret.
        this.log('Saved to this profile and re-synced wired tools, but some did not update:')
        for (const f of syncFailures) {
          this.log(`  - ${f.target}: ${describeFailure(f)}`)
        }
        this.log(`Resolve the above, then re-run \`${this.config.bin} sync\`.`)
      }
      return this.redactSecret(res, Boolean(flags['show-secret']))
    }
    // --json: redact the secret by default (it is commonly logged) and attach the per-tool
    // sync failure list so machine consumers can branch on it.
    const out = this.redactSecret(res, Boolean(flags['show-secret']))
    if (flags.sync) (out as any).sync_failures = syncFailures
    return out
  }

  // Return a --json-safe copy of the rotate response. By default the live secret in `key` is
  // masked (mirrored into `key_redacted`) so it cannot slip into a log; with --show-secret the
  // secret is left intact and a stderr note flags that.
  private redactSecret(res: any, showSecret: boolean): unknown {
    if (!res || typeof res !== 'object' || typeof res.key !== 'string') return res
    if (showSecret) {
      this.logToStderr('Note: --json output contains the live key secret. Handle it like a password.')
      return res
    }
    return { ...res, key: maskKey(res.key), key_redacted: true }
  }
}

// Pull the wired tools that failed to take the new key out of a `sync` result. A failure is a
// parse error or a tool that did not verify against the rotated key.
export function collectSyncFailures(syncResult: unknown): SyncRow[] {
  const rows: SyncRow[] = Array.isArray((syncResult as any)?.synced) ? (syncResult as any).synced : []
  return rows.filter((r) => r && (r.drift === 'parse_error' || r.drift === 'verify_failed' || r.verified === false))
}

function describeFailure(f: SyncRow): string {
  if (f.drift === 'parse_error') return 'config does not parse; left unchanged'
  if (f.reason) return `verify failed: ${f.reason}`
  if (f.verified === false) return 'not verified with the new key'
  return f.drift ?? 'unknown'
}
