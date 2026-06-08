import { Flags } from '@oclif/core'
import { copyFileSync, existsSync, rmSync } from 'node:fs'

import { BaseCommand } from '../base'
import {
  atomicWriteFile,
  checksum,
  renderConfig,
  verifyWiredConfig,
  BYTE_INTEGRATION_ROLLED_BACK,
  type RegistryEntry,
  type VerifyOutcome,
} from './integrate'
import { detectTools } from '../lib/detect'
import { ByteError } from '../lib/errors'
import { findIntegration } from '../lib/integrations'
import * as ui from '../lib/ui'
import { recordVerified, setSelectedModel } from '../lib/wiring'

// One target in an atomic plan: the integration, its config file, and the bookkeeping we
// need to write atomically, verify, and roll back.
interface PlanItem {
  key: string
  integ: RegistryEntry
  path: string
  serialized: string
  parsed: unknown
  // The pre-existing file (if any) backed up here, so a failed batch can be fully restored.
  backup?: string
  existed: boolean
  wrote: boolean
}

export default class Connect extends BaseCommand {
  static description = 'Detect installed coding agents and wire every one Byte can auto-configure, in one shot.'

  static examples = [
    '<%= config.bin %> connect',
    '<%= config.bin %> connect --all --write',
    '<%= config.bin %> connect --only opencode,codex',
    '<%= config.bin %> connect --atomic',
  ]

  static flags = {
    model: Flags.string({ description: 'Model to wire (default: auto, Byte routes to your enabled model)' }),
    preset: Flags.string({
      description: 'Optimization preset to apply before wiring',
      options: ['maximum', 'balanced', 'max_savings', 'lowest_latency', 'reliability_first'],
    }),
    only: Flags.string({ description: 'Comma-separated subset of tool keys to wire' }),
    all: Flags.boolean({ description: 'Wire every detected auto-configurable tool (this is the default)' }),
    write: Flags.boolean({ description: 'Write tool config files (the default for connect)' }),
    atomic: Flags.boolean({
      description: 'All-or-nothing: back up, write, and verify every tool; on any verify failure, roll every config back',
    }),
    yes: Flags.boolean({ char: 'y', description: 'Skip confirmation prompts' }),
  }

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Connect)
    // A Byte key is what gets written into each tool's config, so require one up front.
    const byteKey = this.requireByteKey(flags)
    const model = flags.model || 'auto'
    const bin = this.config.bin

    const only = flags.only ? new Set(flags.only.split(',').map((s) => s.trim()).filter(Boolean)) : null
    const detected = detectTools().filter((d) => d.installed && (!only || only.has(d.key)))
    const targets = detected.filter((d) => d.canAutoWrite)
    const manual = detected.filter((d) => !d.canAutoWrite).map((d) => d.key)

    if (!targets.length) {
      if (!this.jsonEnabled()) {
        this.log('No auto-configurable coding agents detected.')
        if (manual.length) this.log(`Installed but manual: ${manual.join(', ')}. Run \`${bin} integrate <tool>\`.`)
        else this.log(`Install one (e.g. opencode) or wire manually with \`${bin} integrate --list\`.`)
      }
      return { wired: [], manual }
    }

    if (flags.atomic) {
      // The atomic path writes configs directly (it does not delegate to `integrate`), so it
      // must apply the preset here. The non-atomic path passes --preset through to integrate,
      // which applies it, so don't double-apply.
      if (flags.preset) {
        await this.requireToken(flags)
        await this.api(flags).optPatch({ default_mode: flags.preset })
      }
      return this.runAtomic(flags, targets.map((t) => t.key), model, byteKey, manual)
    }

    // --- default (non-atomic) per-tool behavior, unchanged ------------------------------
    const wired: string[] = []
    for (const target of targets) {
      const argv = [target.key, '--write', '--yes', '--model', model, ...(flags.preset ? ['--preset', flags.preset] : [])]
      // sequential keeps config writes + their backups ordered and surfaces the first failure clearly
      // eslint-disable-next-line no-await-in-loop
      await this.config.runCommand('integrate', argv)
      wired.push(target.key)
    }

    // Real smoke test of the shared gateway every config points at: list models, then send a
    // model=auto completion. Only claim "connected" if both pass.
    const probe = await this.smokeTest(byteKey, flags)

    if (this.jsonEnabled()) return { wired, manual, model, verified: probe.ok, probe }
    this.log('')
    if (probe.ok) {
      this.log(`Connected ${wired.length} tool(s): ${wired.join(', ')}  ${ui.theme.ok('✓')} gateway verified (model: ${model}).`)
    } else {
      this.log(`Wired ${wired.length} tool(s): ${wired.join(', ')}; gateway smoke test did not pass: ${probe.reason}.`)
      this.log(`Resolve that, then confirm with \`${bin} run "hi"\` or \`${bin} doctor\`.`)
    }
    if (manual.length) this.log(`Manual setup needed for: ${manual.join(', ')}. Run \`${bin} integrate <tool>\`.`)
    this.log(`Export the Byte key in your shell (see \`${bin} env\`) and start coding.`)
    return { wired, manual, model, verified: probe.ok }
  }

  // --- atomic (opt-in) ------------------------------------------------------------------

  // All-or-nothing wiring: plan → back up every target → write all → verify all through
  // their endpoints → commit. On ANY verify failure (or a mid-write error), restore every
  // backed-up file, delete every file we created, and exit non-zero with the first REAL
  // upstream error. Nothing is left half-written.
  private async runAtomic(flags: Record<string, any>, keys: string[], model: string, byteKey: string, manual: string[]): Promise<unknown> {
    const bin = this.config.bin
    const base = this.baseUrlFrom(flags)

    // 1) Plan. Render every config first; if any one cannot be parsed/rendered, abort before
    //    touching the disk (a clean failure beats a partial write).
    const plan: PlanItem[] = []
    for (const key of keys) {
      const integ = findIntegration(key) as RegistryEntry | undefined
      const file = integ?.build({ baseUrl: base, byteKey, modelAlias: model }).settingsFile
      if (!integ || !file) continue
      const render = renderConfig(file)
      if (render.error || render.serialized === undefined) {
        throw new ByteError(
          `${integ.title}: ${file.path} could not be parsed/rendered; aborting before any write. Fix it or use \`${bin} integrate ${key}\`.`,
          'BYTE_INTEGRATION_PARSE_FAILED',
          1,
        )
      }
      plan.push({ key, integ, path: file.path, serialized: render.serialized, parsed: render.parsed, existed: render.found, wrote: false })
    }
    if (!plan.length) {
      if (!this.jsonEnabled()) this.log('Nothing to wire atomically.')
      return { wired: [], manual, atomic: true }
    }

    // 2) Back up + write every target atomically.
    try {
      for (const item of plan) {
        if (item.existed) {
          item.backup = `${item.path}.byte-bak-${Date.now()}`
          copyFileSync(item.path, item.backup)
        }
        atomicWriteFile(item.path, item.serialized)
        item.wrote = true
      }
    } catch (err) {
      this.rollback(plan)
      throw new ByteError(`Atomic connect aborted while writing; all configs rolled back (${reasonOf(err)}).`, BYTE_INTEGRATION_ROLLED_BACK, 1)
    }

    // 3) Verify every written config through the endpoint it points at.
    const verifications: Array<{ key: string; verify: VerifyOutcome }> = []
    let firstFailure: { key: string; verify: VerifyOutcome } | undefined
    for (const item of plan) {
      // eslint-disable-next-line no-await-in-loop
      const verify = await verifyWiredConfig(item.integ, item.parsed, byteKey, model)
      verifications.push({ key: item.key, verify })
      if (!verify.ok && !firstFailure) firstFailure = { key: item.key, verify }
    }

    // 4a) Any failure → restore everything and exit non-zero with the first real error.
    if (firstFailure) {
      this.rollback(plan)
      const reason = firstFailure.verify.reason || 'verification failed'
      throw new ByteError(
        `Rolled back all ${plan.length} tool(s): ${firstFailure.key} did not verify (${reason}). No config was changed.`,
        BYTE_INTEGRATION_ROLLED_BACK,
        1,
      )
    }

    // 4b) Commit: record each tool as verified, drop the per-file backups (the batch held).
    const profile = this.profileFrom(flags)
    setSelectedModel(profile, model)
    for (const item of plan) {
      const v = verifications.find((x) => x.key === item.key)?.verify
      recordVerified(profile, item.key, { model: v?.model ?? model, path: item.path, baseUrl: base, checksum: checksum(item.serialized) })
      if (item.backup) safeUnlink(item.backup)
    }

    if (this.jsonEnabled()) return { wired: plan.map((p) => p.key), manual, model, atomic: true, verified: true, verifications }
    this.log('')
    this.log(`Connected ${plan.length} tool(s) atomically: ${plan.map((p) => p.key).join(', ')}  ${ui.theme.ok('✓')} all verified (model: ${model}).`)
    if (manual.length) this.log(`Manual setup needed for: ${manual.join(', ')}. Run \`${bin} integrate <tool>\`.`)
    this.log(`Export the Byte key in your shell (see \`${bin} env\`) and start coding.`)
    return { wired: plan.map((p) => p.key), manual, model, atomic: true, verified: true }
  }

  // Undo a batch: restore every backed-up original, and delete any file we created fresh.
  // Best-effort per file so one restore failure can't strand the rest.
  private rollback(plan: PlanItem[]): void {
    for (const item of plan) {
      if (item.wrote && item.backup && existsSync(item.backup)) {
        // Had a prior config: restore it byte-for-byte, then drop the backup.
        try {
          copyFileSync(item.backup, item.path)
          safeUnlink(item.backup)
        } catch {
          /* leave the .bak in place for manual recovery */
        }
      } else if (item.wrote && !item.existed) {
        // We created this file fresh, remove it so the machine returns to its prior state.
        safeUnlink(item.path)
      } else if (item.backup && existsSync(item.backup)) {
        // Backup made but the write never landed (write phase threw); original is intact,
        // just clear the orphaned .bak so nothing is left behind.
        safeUnlink(item.backup)
      }
    }
  }

  // GET /v1/models then POST /v1/chat/completions model=auto, both with the Byte key. Returns
  // a clear reason on failure so connect never prints "connected" for a wiring that won't work.
  private async smokeTest(byteKey: string, flags: Record<string, unknown>): Promise<{ ok: boolean; reason: string }> {
    const api = this.api(flags)
    try {
      await api.models(byteKey)
    } catch (err) {
      const e = err as { code?: string; message?: string }
      return { ok: false, reason: `GET /v1/models failed (${e?.code || e?.message || 'unreachable'})` }
    }
    try {
      const res = (await api.chat(byteKey, { model: 'auto', max_tokens: 1, messages: [{ role: 'user', content: 'ping' }] })) as { id?: string; choices?: unknown[] }
      if (res?.choices?.length || res?.id) return { ok: true, reason: '' }
      return { ok: false, reason: 'chat returned no choices' }
    } catch (err) {
      const e = err as { code?: string; message?: string }
      const code = String(e?.code || e?.message || 'error')
      const reason = code.includes('NOT_CONFIGURED') ? `no model enabled yet; run \`${this.config.bin} setup\` or enable a model` : `POST /v1/chat/completions model=auto failed (${code})`
      return { ok: false, reason }
    }
  }
}

function reasonOf(err: unknown): string {
  if (err instanceof Error) return err.message
  return String(err)
}

function safeUnlink(path: string): void {
  try {
    rmSync(path, { force: true })
  } catch {
    /* best-effort */
  }
}
