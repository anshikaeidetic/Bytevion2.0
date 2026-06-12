import { Flags } from '@oclif/core'
import { existsSync, readFileSync, writeFileSync } from 'node:fs'

import { BaseCommand } from '../base'
import { checksum, renderConfig, verifyWiredConfig, type RegistryEntry, type VerifyOutcome } from './integrate'
import { findIntegration } from '../lib/integrations'
import { profilePathFor, upsertManagedBlock } from '../lib/shell'
import * as ui from '../lib/ui'
import { addWiredTool, getWiring, recordVerified, setSelectedModel } from '../lib/wiring'

type Drift = 'in-sync' | 'reapplied' | 'parse_error' | 'gone' | 'verify_failed'

interface SyncRow {
  target: string
  drift: Drift
  verified: boolean
  model?: string
  reason?: string
}

export default class Sync extends BaseCommand {
  static description = 'Reconcile every wired coding agent to your current Byte key/model and re-verify each (run after rotating a key or switching model).'

  static examples = ['<%= config.bin %> sync', '<%= config.bin %> sync --model byte-2-deepseek-v4-flash']

  static flags = {
    model: Flags.string({ description: 'Model to wire (default: the last wired model, or auto)' }),
    all: Flags.boolean({ description: 'Re-apply to every wired tool (this is the default)' }),
    'no-verify': Flags.boolean({ description: 'Reconcile config drift but skip the re-verification probe' }),
    yes: Flags.boolean({ char: 'y', description: 'Skip confirmation prompts' }),
  }

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Sync)
    const byteKey = this.wiringByteKey(flags)
    const profile = this.profileFrom(flags)
    const base = this.baseUrlFrom(flags)
    const wiring = getWiring(profile)
    const tools = wiring.tools
    if (!tools.length) {
      if (!this.jsonEnabled()) this.log(`No wired tools yet. Run \`${this.config.bin} connect\` first.`)
      return { synced: [] }
    }
    const model = flags.model || wiring.model || 'auto'
    if (flags.model) setSelectedModel(profile, flags.model)

    const rows: SyncRow[] = []
    for (const entry of tools) {
      // eslint-disable-next-line no-await-in-loop
      rows.push(await this.reconcileOne(flags, entry.key, model, base, byteKey))
    }

    const refreshed = this.refreshManagedEnvBlocks(byteKey)
    if (this.jsonEnabled()) return { synced: rows, model, envBlocks: refreshed }
    for (const r of rows) this.log(`${r.target.padEnd(16)} ${describe(r)}`)
    for (const path of refreshed) this.log(`${'env block'.padEnd(16)} refreshed ${path}`)
    return { synced: rows, model, envBlocks: refreshed }
  }

  // A rotated or re-minted key leaves stale BYTE_API_KEY exports in shell profiles, which
  // then outvote the fresh key in every new terminal; sync rewrites every managed block
  // that exists with the current key.
  private refreshManagedEnvBlocks(byteKey: string): string[] {
    const refreshed: string[] = []
    for (const shell of ['powershell', 'bash', 'zsh', 'fish'] as const) {
      const path = profilePathFor(shell)
      if (!path || !existsSync(path)) continue
      try {
        const before = readFileSync(path, 'utf8')
        if (!before.includes('BYTE_API_KEY')) continue
        const next = upsertManagedBlock(before, shell, [['BYTE_API_KEY', byteKey]])
        if (next !== before) {
          writeFileSync(path, next)
          refreshed.push(path)
        }
      } catch {
        continue
      }
    }
    return refreshed
  }

  // Reconcile ONE tool: compare what's on disk to what Byte would write now. Only re-write
  // when the config has drifted (key/model change, or a hand-edit); otherwise just re-verify.
  // This is the "reconcile + re-verify, don't blindly re-run" contract.
  private async reconcileOne(flags: Record<string, any>, key: string, model: string, base: string, byteKey: string): Promise<SyncRow> {
    const integ = findIntegration(key) as RegistryEntry | undefined
    const file = integ?.build({ baseUrl: base, byteKey, modelAlias: model }).settingsFile
    // No writer for this tool (env-only / manual): nothing on disk to reconcile.
    if (!integ || !file) {
      await this.runIntegrate(key, model)
      return { target: key, drift: 'reapplied', verified: false, model }
    }

    // What `integrate --write` would produce now, plus the current on-disk text. Same
    // serializer for both sides, so the comparison is purely semantic (no whitespace noise).
    const render = renderConfig(file)
    if (render.error || render.serialized === undefined) {
      // Can't parse/render → report drift; never clobber an unparsable file via blind re-run.
      return { target: key, drift: 'parse_error', verified: false, model }
    }
    const wantChecksum = checksum(render.serialized)

    // File is gone, re-apply it.
    if (!render.found) {
      await this.runIntegrate(key, model)
      const verify = await this.verifyAndRecord(flags, integ, render.parsed, byteKey, model, file.path, base, wantChecksum)
      return this.rowFrom(key, 'gone', model, verify)
    }

    // Drift = on-disk config no longer matches what Byte would write (key/model change or a
    // hand-edit). Only then do we re-write; otherwise just re-verify.
    if (render.before !== render.serialized) {
      await this.runIntegrate(key, model)
      const verify = await this.verifyAndRecord(flags, integ, render.parsed, byteKey, model, file.path, base, wantChecksum)
      return this.rowFrom(key, 'reapplied', model, verify)
    }
    const verify = await this.verifyAndRecord(flags, integ, render.parsed, byteKey, model, file.path, base, wantChecksum)
    return this.rowFrom(key, 'in-sync', model, verify)
  }

  private rowFrom(key: string, drift: Drift, model: string, verify: VerifyOutcome | undefined): SyncRow {
    if (!verify) return { target: key, drift, verified: false, model }
    if (verify.ok) return { target: key, drift, verified: true, model: verify.model ?? model }
    return { target: key, drift: drift === 'in-sync' ? 'verify_failed' : drift, verified: false, model, reason: verify.reason }
  }

  // Re-apply current key/model to a tool by delegating to the audited `integrate --write`
  // path (atomic write + backup live there). Verification is handled separately by sync so
  // it can record drift; pass --no-verify to integrate to avoid a duplicate probe.
  private async runIntegrate(key: string, model: string): Promise<void> {
    await this.config.runCommand('integrate', [key, '--write', '--yes', '--no-verify', '--model', model])
  }

  private async verifyAndRecord(
    flags: Record<string, any>,
    integ: RegistryEntry,
    parsedConfig: unknown,
    byteKey: string,
    model: string,
    path: string,
    base: string,
    checksumValue: string,
  ): Promise<VerifyOutcome | undefined> {
    if (flags['no-verify']) {
      // Still pin the manifest to the reconciled state, just without a fresh verification stamp.
      addWiredTool(this.profileFrom(flags), integ.key, { model, path, baseUrl: base, checksum: checksumValue })
      return undefined
    }
    const verify = await verifyWiredConfig(integ, parsedConfig, byteKey, model)
    if (verify.ok) {
      recordVerified(this.profileFrom(flags), integ.key, { model, path, baseUrl: base, checksum: checksumValue })
    } else {
      // Verification failed, but the reconciled config is on disk: keep the manifest in sync
      // (checksum/model) so the next run sees no false drift; just don't stamp lastVerifiedAt.
      addWiredTool(this.profileFrom(flags), integ.key, { model, path, baseUrl: base, checksum: checksumValue })
    }
    return verify
  }
}

function describe(r: SyncRow): string {
  switch (r.drift) {
    case 'reapplied':
      return r.verified ? `re-applied (key/model changed), verified` : `re-applied (key/model changed)${r.reason ? `, verify failed: ${r.reason}` : ''}`
    case 'gone':
      return r.verified ? `config was missing, re-applied and verified` : `config was missing, re-applied`
    case 'parse_error':
      return ui.theme.bad('config does not parse; left unchanged, fix it then re-run')
    case 'verify_failed':
      return ui.theme.bad(`in sync but verify failed: ${r.reason}`)
    default:
      return r.verified ? 'in sync, re-verified' : 'in sync'
  }
}
