import { Args, Flags } from '@oclif/core'
import { copyFileSync, existsSync, readdirSync, readFileSync, rmSync, statSync } from 'node:fs'
import { basename, dirname, join } from 'node:path'

import { BaseCommand } from '../base'
import { atomicWriteFile, type RegistryEntry } from './integrate'
import { parseConfig, stringifyConfig, type SettingsFormat } from '../lib/config-formats'
import { ByteError } from '../lib/errors'
import { findIntegration } from '../lib/integrations'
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

    const action = path ? this.undoConfig(integ, file?.format ?? 'json', path) : { kind: 'forget' as const }
    // Always drop the manifest entry last, so a restore failure does not also lose the record.
    const removed = removeWiredTool(profile, integ.key)

    if (this.jsonEnabled()) return { status: 'disconnected', tool: integ.key, path: path ?? null, action: action.kind, detail: action, forgotten: Boolean(removed) }
    this.reportAction(integ.title, path, action)
    this.log(`Forgot the wiring entry for ${integ.title}. Re-wire any time with \`${this.config.bin} integrate ${integ.key}\`.`)
    return { status: 'disconnected', tool: integ.key, path: path ?? null, action: action.kind }
  }

  // Reverse the on-disk change for one tool: prefer restoring the newest `.byte-bak-*`; if no
  // backup exists, strip the Byte block (and delete the file if it then has no real content).
  private undoConfig(integ: RegistryEntry, format: SettingsFormat, path: string): DisconnectAction {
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
      // Unparsable (or a TOML file the tiny parser refuses): never clobber it; tell the user.
      return { kind: 'manual', reason: `${path} could not be parsed safely; remove the Byte entry by hand.` }
    }
    const { changed, empty } = stripByteBlock(parsed, integ)
    if (!changed) return { kind: 'manual', reason: `no Byte block found in ${path}; nothing removed.` }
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
  | { kind: 'manual'; reason: string }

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
// Two shapes cover every auto-writer in the registry:
//   - a named "byte" sub-table (codex/opencode/zed/mods): delete the `byte` key under its
//     parent chain (e.g. provider.byte, model_providers.byte, language_models.openai_compatible.byte),
//     pruning now-empty ancestor containers, and reset any top-level pointer (model_provider,
//     model) that names byte.
//   - an env block (claude-code, gptme): delete just the Byte env vars the writer set.
export function stripByteBlock(parsed: any, integ: RegistryEntry): { changed: boolean; empty: boolean } {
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

  // Env-style writers: remove only the Byte env vars this integration set. We derive the exact
  // keys from build()'s env list rather than guessing.
  const envKeys = byteEnvKeys(integ)
  for (const container of [parsed.env, parsed]) {
    if (container && typeof container === 'object') {
      for (const k of envKeys) {
        if (k in container) {
          delete container[k]
          changed = true
        }
      }
    }
  }
  if (parsed.env && typeof parsed.env === 'object' && isEmptyObject(parsed.env)) delete parsed.env

  return { changed, empty: isEmptyObject(parsed) || onlySchema(parsed) }
}

// The env var names this integration writes (from its build() output), so disconnect deletes
// exactly those and nothing the user added.
function byteEnvKeys(integ: RegistryEntry): string[] {
  try {
    const built = integ.build({ baseUrl: 'https://example.invalid', byteKey: 'byte', modelAlias: 'auto' })
    return (built.env ?? []).map(([k]) => k)
  } catch {
    return []
  }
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
