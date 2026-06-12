import { Args, Flags } from '@oclif/core'
import { copyFileSync, existsSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { basename, dirname, join } from 'node:path'

import { BaseCommand } from '../base'
import { atomicWriteFile, type RegistryEntry } from './integrate'
import { parseConfig, stringifyConfig, type SettingsFormat } from '../lib/config-formats'
import { ByteError } from '../lib/errors'
import { findIntegration } from '../lib/integrations'
import { profilePathFor, stripManagedBlock, type Shell } from '../lib/shell'
import { getWiring, removeWiredTool } from '../lib/wiring'

export default class Disconnect extends BaseCommand {
  static description = 'Undo `bytevion connect`/`integrate` for a tool: restore its pre-Byte config (or remove the Byte block) and drop the wiring entry.'

  static examples = [
    '<%= config.bin %> disconnect opencode',
    '<%= config.bin %> disconnect codex --yes',
  ]

  static args = {
    tool: Args.string({ description: 'Tool to disconnect (see `bytevion sync` / `bytevion integrate --status`)', required: true }),
  }

  static flags = {
    yes: Flags.boolean({ char: 'y', description: 'Skip the confirmation prompt' }),
    force: Flags.boolean({ char: 'f', description: 'Alias for --yes' }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(Disconnect)
    const profile = this.profileFrom(flags)
    const integ = findIntegration(args.tool) as RegistryEntry | undefined
    if (!integ) {
      throw new ByteError(`Unknown tool "${args.tool}". Run \`${this.config.bin} integrate --list\` to see supported tools.`, 'BYTE_INTEGRATION_UNKNOWN', 2)
    }

    // The config path Byte wrote, recorded in the wiring manifest. Fall back to the registry's
    // settingsFile path so we can still clean a tool whose manifest entry predates path tracking.
    const wiring = getWiring(profile)
    const entry = wiring.tools.find((t) => t.key === integ.key)
    const base = entry?.baseUrl || this.baseUrlFrom(flags)
    const file = integ.build({ baseUrl: base, byteKey: this.optionalByteKey(flags) || 'byte', modelAlias: 'auto' }).settingsFile
    const path = entry?.path || file?.path

    if (!entry && !path) {
      // Nothing recorded and no writable config: this tool was env-only/manual, so there is
      // nothing on disk to undo. Tell the user how to finish by hand and stop.
      if (!this.jsonEnabled()) {
        this.log(`${integ.title} was not auto-wired (env-only or manual). Unset its Byte env vars (see \`${this.config.bin} env\`).`)
      }
      return { status: 'noop', tool: integ.key, reason: 'env_only_or_not_wired' }
    }

    const ok = await this.confirmDestructive(`Disconnect ${integ.title}? Byte will restore its previous config (or remove the Byte block) and forget the wiring.`, flags)
    if (!ok) {
      if (!this.jsonEnabled()) this.log('Aborted. No changes made.')
      return { status: 'aborted', tool: integ.key }
    }

    const action = path ? this.undoConfig(integ, file?.format ?? 'json', path, base) : { kind: 'forget' as const }
    // BV-022: only forget the wiring once the on-disk Byte block was actually removed/restored
    // (or there was nothing to clean). If the file could not be cleaned (unparseable, a failed
    // restore, a rewrite error), KEEP the manifest entry so the still-active wiring stays
    // tracked - dropping it would leave an active-but-untracked Byte block that `sync`/
    // `disconnect` could no longer manage.
    const cleaned = actionRemovedBlock(action.kind)
    const removed = cleaned ? removeWiredTool(profile, integ.key) : undefined
    // When the LAST wired tool is gone, the managed env block in the shell profile is a
    // stale key with no consumer - strip it from every known profile file (best-effort).
    if (cleaned && getWiring(profile).tools.length === 0) this.stripManagedEnvBlocks()

    if (this.jsonEnabled()) {
      return {
        status: cleaned ? 'disconnected' : 'kept_wired',
        tool: integ.key,
        path: path ?? null,
        action: action.kind,
        detail: action,
        forgotten: Boolean(removed),
      }
    }
    this.reportAction(integ.title, path, action)
    if (cleaned) {
      this.log(`Forgot the wiring entry for ${integ.title}. Re-wire any time with \`${this.config.bin} integrate ${integ.key}\`.`)
      return { status: 'disconnected', tool: integ.key, path: path ?? null, action: action.kind }
    }
    this.log(`Kept the wiring entry for ${integ.title} (its config still appears wired). Resolve the above, then re-run \`${this.config.bin} disconnect ${integ.key}\`.`)
    return { status: 'kept_wired', tool: integ.key, path: path ?? null, action: action.kind }
  }

  // Strip the marker-fenced Byte env block from every known shell profile. Best-effort:
  // a missing or unwritable profile never fails the disconnect.
  private stripManagedEnvBlocks(): void {
    const shells: Shell[] = ['bash', 'zsh', 'fish', 'powershell']
    for (const shell of shells) {
      const path = profilePathFor(shell)
      if (!path || !existsSync(path)) continue
      try {
        const before = readFileSync(path, 'utf8')
        const next = stripManagedBlock(before)
        if (next !== before) writeFileSync(path, next)
      } catch {
        /* best-effort */
      }
    }
  }

  // Reverse the on-disk change for one tool: prefer restoring the newest `.byte-bak-*`; if no
  // backup exists, strip the Byte block (and delete the file if it then has no real content).
  // `base` is the gateway base-url Byte wired, used to value-gate flat-key strips so a user's
  // own pre-Byte credentials are never destroyed.
  private undoConfig(integ: RegistryEntry, format: SettingsFormat, path: string, base: string): DisconnectAction {
    const backup = newestBackup(path)
    if (backup) {
      try {
        copyFileSync(backup, path)
      } catch (err) {
        // Leave every backup in place for manual recovery rather than half-restoring.
        return { kind: 'restore_failed', backup, reason: err instanceof Error ? err.message : String(err) }
      }
      // Restore succeeded: clear all of Byte's backups for this path so none linger.
      const cleared = removeBackups(path)
      return { kind: 'restored', backup, cleared }
    }

    // No backup: either Byte created this file fresh, or backups were already cleaned. Remove
    // just the Byte block; if that empties the config Byte authored, delete the file.
    if (!existsSync(path)) return { kind: 'already_gone' }
    let raw: string
    try {
      raw = readFileSync(path, 'utf8')
    } catch (err) {
      return { kind: 'manual', reason: `could not read ${path}: ${err instanceof Error ? err.message : String(err)}` }
    }
    let parsed: any
    try {
      parsed = parseConfig(format, raw)
    } catch {
      // Unparsable (or a TOML/YAML file the tiny parser refuses): never clobber it. Keep the
      // wiring entry (the Byte block is still on disk and active) and tell the user.
      return { kind: 'manual', reason: `${path} could not be parsed safely; the Byte entry is still in place - remove it by hand.` }
    }
    const { changed, empty } = stripByteBlock(parsed, integ, { baseUrl: base })
    // Nothing matched: the Byte block is not on disk (already removed, or never written here).
    // It is not active, so this is a clean no-op and the wiring entry can be forgotten.
    if (!changed) return { kind: 'not_found', path }
    if (empty) {
      // The config held only what Byte wrote → remove the file so the tool returns to pristine.
      safeUnlink(path)
      return { kind: 'deleted', path }
    }
    try {
      atomicWriteFile(path, stringifyConfig(format, parsed))
    } catch (err) {
      return { kind: 'manual', reason: `could not rewrite ${path}: ${err instanceof Error ? err.message : String(err)}` }
    }
    return { kind: 'stripped', path }
  }

  private reportAction(title: string, path: string | undefined, action: DisconnectAction): void {
    switch (action.kind) {
      case 'restored':
        this.log(`Restored ${title}'s previous config from ${action.backup}.`)
        break
      case 'deleted':
        this.log(`Removed the Byte-created config for ${title} (${action.path}).`)
        break
      case 'stripped':
        this.log(`Removed the Byte block from ${title}'s config (${action.path}).`)
        break
      case 'already_gone':
        this.log(`${title}'s config (${path}) was already gone; nothing to restore.`)
        break
      case 'not_found':
        this.log(`No Byte block found in ${title}'s config (${action.path}); nothing to remove.`)
        break
      case 'forget':
        this.log(`${title} had no Byte-written config file; just forgetting the wiring.`)
        break
      case 'restore_failed':
        this.logToStderr(`Could not restore ${title} from ${action.backup}: ${action.reason}. The backup was left in place.`)
        break
      case 'manual':
        this.logToStderr(`Left ${title}'s config unchanged: ${action.reason}`)
        break
    }
  }
}

// The outcome of undoing one tool's on-disk config, discriminated for both the JSON payload
// and the human report.
type DisconnectAction =
  | { kind: 'restored'; backup: string; cleared: number }
  | { kind: 'restore_failed'; backup: string; reason: string }
  | { kind: 'deleted'; path: string }
  | { kind: 'stripped'; path: string }
  | { kind: 'already_gone' }
  | { kind: 'forget' }
  | { kind: 'not_found'; path: string }
  | { kind: 'manual'; reason: string }

// Whether a disconnect action means the on-disk Byte block is gone (removed/restored) or was
// never there - i.e. the wiring entry is safe to forget. `manual` and `restore_failed` leave
// the block in place, so the wiring is KEPT for them (BV-022).
function actionRemovedBlock(kind: DisconnectAction['kind']): boolean {
  return kind === 'restored' || kind === 'deleted' || kind === 'stripped' || kind === 'already_gone' || kind === 'forget' || kind === 'not_found'
}

// All `<path>.byte-bak-*` siblings of a config file, the exact naming integrate/connect use.
export function listBackups(path: string): string[] {
  const dir = dirname(path)
  const prefix = `${basename(path)}.byte-bak-`
  let names: string[]
  try {
    names = readdirSync(dir)
  } catch {
    return []
  }
  return names.filter((n) => n.startsWith(prefix)).map((n) => join(dir, n))
}

// The most recent backup (by mtime, then by the millisecond suffix in the name), or undefined.
export function newestBackup(path: string): string | undefined {
  const backups = listBackups(path)
  if (!backups.length) return undefined
  let best: string | undefined
  let bestKey = -1
  for (const b of backups) {
    let mtime = 0
    try {
      mtime = statSync(b).mtimeMs
    } catch {
      /* fall back to the name suffix */
    }
    // The suffix is the backup's creation timestamp, so the highest suffix is the newest backup.
    // Fall back to the file mtime only when the suffix is not a parseable number.
    const suffix = Number(b.slice(b.lastIndexOf('.byte-bak-') + '.byte-bak-'.length))
    const key = Number.isNaN(suffix) ? mtime : suffix
    if (key >= bestKey) {
      bestKey = key
      best = b
    }
  }
  return best
}

// Remove every `.byte-bak-*` for this path; returns how many were cleared.
function removeBackups(path: string): number {
  let n = 0
  for (const b of listBackups(path)) {
    safeUnlink(b)
    n++
  }
  return n
}

// Remove the Byte-written portion of a parsed config in place. Returns whether anything was
// removed and whether the config is now effectively empty (only what Byte authored remained).
//
// Every auto-writer shape is covered, driven off the registry's verifyPath + `strip` metadata:
//   - a named "byte" sub-table (codex/opencode/zed/mods): delete the `byte` key under its
//     parent chain, pruning now-empty ancestor containers, and reset Codex's model_provider/
//     model pointers.
//   - FLAT-KEY writers (aider openai-api-base/key; goose GOOSE_*/OPENAI_HOST; gptme +
//     claude-code env.*): remove the unit of keys Byte wrote, gated on the sentinel key's value
//     still equalling Byte's gateway - so a user's own pre-Byte keys are never destroyed
//     (BV-016/048). The Byte secret leaves with the unit (BV-035).
//   - ARRAY writers (continue/pearai models[]; aichat clients[]): remove every entry matching
//     the writer's stable model-independent identity (BV-035; also clears stale duplicates).
//   - dangling top-level model pointers (opencode model:"byte/...", aider model:"openai/...") are
//     cleared when the file is kept for another provider (BV-044).
//
// `ctx.baseUrl` is the gateway base Byte wired; it value-gates the flat-key strips.
export function stripByteBlock(parsed: any, integ: RegistryEntry, ctx: { baseUrl?: string } = {}): { changed: boolean; empty: boolean } {
  if (!parsed || typeof parsed !== 'object') return { changed: false, empty: false }
  let changed = false

  const verifyPath = Array.isArray(integ.verifyPath) ? integ.verifyPath : []
  const byteIdx = verifyPath.lastIndexOf('byte')
  if (byteIdx >= 0) {
    // Walk to the parent that holds the `byte` key, then delete it and prune empties upward.
    const chain = verifyPath.slice(0, byteIdx) // ancestors above `byte`
    const parents: Array<{ obj: any; key: string }> = []
    let cur: any = parsed
    let ok = true
    for (const key of chain) {
      if (cur && typeof cur === 'object' && key in cur && cur[key] && typeof cur[key] === 'object') {
        parents.push({ obj: cur, key })
        cur = cur[key]
      } else {
        ok = false
        break
      }
    }
    if (ok && cur && typeof cur === 'object' && cur.byte !== undefined) {
      delete cur.byte
      changed = true
      // Prune ancestors that became empty after dropping byte.
      let child = cur
      for (let i = parents.length - 1; i >= 0; i--) {
        if (isEmptyObject(child)) {
          delete parents[i].obj[parents[i].key]
          child = parents[i].obj
        } else break
      }
    }
    // Drop top-level pointers that referenced byte (Codex sets model_provider="byte"/model).
    if (parsed.model_provider === 'byte') {
      delete parsed.model_provider
      delete parsed.model
      changed = true
    }
  }

  const strip = integ.strip
  // FLAT-KEY unit (aider/goose/gptme/claude-code). Remove the whole unit Byte wrote, but only
  // when the sentinel key's on-disk value still points at Byte's gateway - so a user's own
  // pre-Byte values are preserved, and Byte's secret is removed with the unit.
  if (strip?.flatUnit) {
    const { container: where, keys, sentinel } = strip.flatUnit
    const container = where === 'env' ? parsed.env : parsed
    if (container && typeof container === 'object' && !Array.isArray(container)) {
      const sentinelVal = container[sentinel]
      if (typeof sentinelVal === 'string' && isByteBase(sentinelVal, ctx.baseUrl)) {
        for (const k of keys) {
          if (k in container) {
            delete container[k]
            changed = true
          }
        }
      }
    }
    if (parsed.env && typeof parsed.env === 'object' && isEmptyObject(parsed.env)) delete parsed.env
  }

  // ARRAY writer (continue/pearai/aichat). Remove every entry Byte authored (matched by the
  // writer's stable identity), which also clears any stale duplicate left by an older re-wire.
  if (strip?.array) {
    const { arrayKey, identity } = strip.array
    const arr = parsed[arrayKey]
    if (Array.isArray(arr)) {
      const kept = arr.filter((e) => !identity(e))
      if (kept.length !== arr.length) {
        changed = true
        if (kept.length === 0) delete parsed[arrayKey]
        else parsed[arrayKey] = kept
      }
    }
  }

  // Dangling top-level model pointers (BV-044): clear a pointer that still names a Byte target
  // even when the file is kept for another provider, so the tool does not resolve a model that
  // points at the just-removed Byte provider.
  for (const ptr of strip?.modelPointers ?? []) {
    const val = parsed[ptr.key]
    if (typeof val === 'string' && ptr.prefixes.some((p) => val.startsWith(p))) {
      delete parsed[ptr.key]
      changed = true
    }
  }

  return { changed, empty: isEmptyObject(parsed) || onlySchema(parsed) }
}

// True when a configured endpoint string still points at Byte's gateway base (ignoring a
// trailing slash and a trailing `/v1` segment, since the openai writers append `/v1` and the
// anthropic/host writers do not). Used to value-gate flat-key strips: when the gateway base is
// unknown (a legacy manifest), we cannot prove ownership, so we refuse to delete (never-worse -
// the user's keys are preserved; a leftover Byte block is cleaned on the next wired disconnect).
function isByteBase(endpoint: string, base?: string): boolean {
  if (!base) return false
  return normBase(endpoint) === normBase(base)
}

function normBase(u: string): string {
  return String(u).trim().replace(/\/+$/, '').replace(/\/v1$/, '').toLowerCase()
}

function isEmptyObject(v: any): boolean {
  return v !== null && typeof v === 'object' && !Array.isArray(v) && Object.keys(v).length === 0
}

// A config that holds only a `$schema` pointer (opencode seeds one) is effectively empty for
// the purposes of "did Byte author everything here".
function onlySchema(v: any): boolean {
  if (!v || typeof v !== 'object' || Array.isArray(v)) return false
  const keys = Object.keys(v)
  return keys.length === 1 && keys[0] === '$schema'
}

function safeUnlink(path: string): void {
  try {
    rmSync(path, { force: true })
  } catch {
    /* best-effort */
  }
}
