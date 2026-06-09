import { Args } from '@oclif/core'

import { BaseCommand } from '../../base'
import { ByteError } from '../../lib/errors'
import { LOCKING_PRESET_VALUES } from '../../lib/presets'

// Collect the toggle keys the server actually understands from an `opt show` payload, so a
// typo'd layer name is rejected (BV-049/BV-011) instead of silently "succeeding". Two sources,
// unioned, because the CLI surfaces both spellings:
//   - layers[].key            — the per-layer optimization keys (verified_reuse, …)
//   - boolean fields on the   — the settings booleans (compression_enabled, response_cache_enabled, …)
//     settings object           which `opt set` patches directly
// `default_mode`/`cache_mode` and other non-boolean settings are intentionally excluded: they are
// not on/off layers. Returns an empty set when the payload is unusable so the caller can decide
// whether to fall back to permissive behavior.
export function knownOptKeys(payload: any): Set<string> {
  const keys = new Set<string>()
  if (!payload || typeof payload !== 'object') return keys
  const layers = Array.isArray(payload.layers) ? payload.layers : []
  for (const l of layers) {
    if (l && typeof l.key === 'string' && l.key) keys.add(l.key)
  }
  const settings = payload.settings && typeof payload.settings === 'object' ? payload.settings : payload
  if (settings && typeof settings === 'object') {
    for (const [k, v] of Object.entries(settings)) {
      // Only boolean settings are individually toggleable layers.
      if (typeof v === 'boolean') keys.add(k)
    }
  }
  return keys
}

export default class OptSet extends BaseCommand {
  static description = 'Toggle a single optimization layer on or off. See field names with `bytevion opt show --json`.'

  static examples = ['<%= config.bin %> opt set compression_enabled off', '<%= config.bin %> opt set response_cache_enabled on']

  static args = {
    flag: Args.string({ description: 'Optimization field name', required: true }),
    value: Args.string({ description: 'on or off', required: true, options: ['on', 'off', 'true', 'false'] }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(OptSet)
    await this.requireToken(flags)
    const enabled = args.value === 'on' || args.value === 'true'

    // Fetch the current optimization view ONCE: we use it both to validate the requested layer
    // name (BV-011) and to warn when a locking preset will override this toggle. We always fetch
    // (json or not) so an unknown layer name is rejected before we send a no-op PATCH the server
    // would accept silently.
    let current: any
    try {
      current = await this.api(flags).optShow()
    } catch {
      // The lookup failed (offline / transient). We cannot validate against the server set, so we
      // fall through to the PATCH rather than block a legitimate toggle on a flaky read (never-worse).
      current = undefined
    }

    if (current !== undefined) {
      const known = knownOptKeys(current)
      // Only reject when we actually learned a non-empty key set; an empty set means an old/sparse
      // server we cannot validate against, so we stay permissive there.
      if (known.size > 0 && !known.has(args.flag)) {
        const suggestions = [...known].sort().slice(0, 12).join(', ')
        throw new ByteError(
          `Unknown optimization layer "${args.flag}". Run \`bytevion opt show --json\` to see the valid field names${suggestions ? ` (e.g. ${suggestions})` : ''}.`,
          'BYTE_OPT_LAYER_UNKNOWN',
          2,
        )
      }
    }

    const settings = current?.settings ?? current
    const activeMode = typeof settings?.default_mode === 'string' ? settings.default_mode : undefined

    const res = await this.api(flags).optPatch({ [args.flag]: enabled })
    if (!this.jsonEnabled()) {
      this.log(`Set ${args.flag} = ${enabled}.`)
      if (activeMode && LOCKING_PRESET_VALUES.includes(activeMode)) {
        this.log(`  Note: mode "${activeMode}" controls layers automatically. Run \`bytevion opt preset manual\` first to control individual layers.`)
      }
    }
    return res
  }
}
