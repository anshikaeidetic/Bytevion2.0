import { Args, Flags } from '@oclif/core'
import { createHash } from 'node:crypto'
import { copyFileSync, existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'

import { BaseCommand } from '../base'
import { ByteApi } from '../lib/api'
import { ByteError } from '../lib/errors'
import { parseConfig, stringifyConfig, type SettingsFormat } from '../lib/config-formats'
import { detectTools } from '../lib/detect'
import { findIntegration, listIntegrations, type Integration, type SettingsFile } from '../lib/integrations'
import { detectShell, formatEnvBlock } from '../lib/shell'
import { interactive } from '../lib/tty'
import * as ui from '../lib/ui'
import { withTimeout } from '../lib/util'
import { addWiredTool, recordVerified, setSelectedModel } from '../lib/wiring'

// The integrations registry (lib/integrations.ts) exposes two optional hardening hooks per
// entry. They are read defensively here so this command compiles and runs whether or not a
// given entry (or the registry build) defines them yet. Absent hooks fall back to today's
// behavior (never-worse).
//   - verifyPath: the dotted key the writer set, e.g. ['env','ANTHROPIC_BASE_URL'].
//   - endpointFrom(cfg): extract the configured base-url from a parsed config.
export interface RegistryEntry extends Integration {
  verifyPath?: string[]
  endpointFrom?: (cfg: unknown) => string | undefined
}

type WireState = 'wired' | 'unwired' | 'parse_error' | 'manual' | 'not-installed'

// Byte error codes this surface introduces. Kept here (the file that owns the integrate
// flow) so connect.ts and sync.ts can share them without redefining strings.
export const BYTE_INTEGRATION_PARSE_FAILED = 'BYTE_INTEGRATION_PARSE_FAILED'
export const BYTE_INTEGRATION_VERIFY_FAILED = 'BYTE_INTEGRATION_VERIFY_FAILED'
export const BYTE_INTEGRATION_ROLLED_BACK = 'BYTE_INTEGRATION_ROLLED_BACK'

export interface VerifyOutcome {
  ok: boolean
  model?: string
  ms?: number
  reason?: string
  endpoint?: string
  // BYTE_INTEGRATION_VERIFY_FAILED on a failed probe (omitted on success); lets machine
  // consumers (and connect --atomic) key off a stable code rather than parsing the reason.
  code?: string
}

export default class Integrate extends BaseCommand {
  static description = 'Wire a coding harness or SDK to Byte (Claude Code, Codex, opencode, Cursor, Cline, Aider, …).'

  static examples = [
    '<%= config.bin %> integrate --list',
    '<%= config.bin %> integrate opencode --write',
    '<%= config.bin %> integrate claude-code --write --model byte-2-deepseek-chat',
    '<%= config.bin %> integrate codex --dry-run',
  ]

  static args = {
    target: Args.string({ description: 'Target to wire (run --list to see all)', required: false }),
  }

  static flags = {
    list: Flags.boolean({ description: 'List supported targets and live readiness' }),
    status: Flags.boolean({ description: 'Show installed tools and whether each is wired / unwired / manual' }),
    shell: Flags.string({ description: 'Shell syntax for env output', options: ['bash', 'zsh', 'fish', 'powershell', 'cmd'] }),
    write: Flags.boolean({ description: 'Write tool config files (a timestamped .bak is kept)' }),
    'dry-run': Flags.boolean({ description: 'Show the new config and a diff vs the existing file, but write nothing' }),
    'no-verify': Flags.boolean({ description: 'Skip the post-write 1-token probe through the wired endpoint' }),
    yes: Flags.boolean({ char: 'y', description: 'Skip confirmation prompts' }),
    key: Flags.string({ description: 'Byte API key to use (defaults to the saved profile key)' }),
    model: Flags.string({ description: 'Model to wire (default: auto, Byte routes to your enabled model)' }),
    preset: Flags.string({
      description: 'Apply this optimization preset to the org before wiring',
      options: ['balanced', 'max_savings', 'lowest_latency', 'reliability_first'],
    }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(Integrate)
    if (flags.list) return this.showList(flags)
    if (flags.status) return this.showStatus(flags)

    let target = args.target
    if (!target) {
      if (interactive() && !this.jsonEnabled()) {
        target = await ui.select<string>({
          message: 'Connect which tool?',
          options: listIntegrations().map((i) => ({ value: i.key, label: i.title, hint: i.compat })),
        })
      } else {
        return this.showList(flags)
      }
    }

    const integ = findIntegration(target) as RegistryEntry | undefined
    if (!integ) return this.error(`Unknown target "${target}". Run \`${this.config.bin} integrate --list\`.`, { exit: 2 })

    const byteKey = flags.key || this.requireByteKey(flags)
    const base = this.baseUrlFrom(flags)
    const shell = detectShell(flags.shell)
    const modelAlias = flags.model || 'auto'
    const dryRun = Boolean(flags['dry-run'])

    if (flags.preset && !dryRun) {
      this.requireToken(flags)
      await this.api(flags).optPatch({ default_mode: flags.preset })
    }

    if (integ.compat === 'anthropic' && !dryRun) {
      const exists = await this.messagesEndpointExists(base, byteKey)
      if (!exists) {
        this.warn(`${integ.title} needs Byte's Anthropic endpoint (/v1/messages). The values below are correct once it is enabled.`)
      }
    }

    const result = integ.build({ baseUrl: base, byteKey, modelAlias })
    const jsonOut: Record<string, unknown> = { target: integ.key, compat: integ.compat, model: modelAlias, env: Object.fromEntries(result.env) }

    if (!this.jsonEnabled()) {
      this.log(`Integrating ${integ.title} (${integ.compat}-compatible):`)
      this.log('')
      for (const line of result.instructions) this.log(`  ${line}`)
      if (result.env.length) {
        this.log('')
        this.log('  Environment:')
        for (const line of formatEnvBlock(shell, result.env).split('\n')) this.log(`    ${line}`)
      }
    }

    if (result.settingsFile) {
      if (dryRun) {
        const plan = this.renderDryRun(result.settingsFile)
        jsonOut.dryRun = plan
      } else if (flags.write) {
        const written = this.writeSettings(result.settingsFile)
        if (written) {
          this.recordWiring(flags, integ.key, modelAlias, { path: result.settingsFile.path, baseUrl: base, checksum: written.checksum })
          const verify = await this.maybeVerify(flags, integ, written.parsed, byteKey, modelAlias)
          if (verify) jsonOut.verify = verify
        }
      } else if (!this.jsonEnabled()) {
        this.log('')
        this.log(`  Tip: re-run with --write to update ${result.settingsFile.path} automatically (or --dry-run to preview).`)
      }
    }

    return jsonOut
  }

  // Remember what we wired (key, model, path, base-url, checksum) so `bytevion sync` can
  // reconcile + re-verify on key/model changes instead of blindly re-running.
  private recordWiring(flags: Record<string, any>, key: string, modelAlias: string, detail: { path: string; baseUrl: string; checksum: string }): void {
    const profile = this.profileFrom(flags)
    addWiredTool(profile, key, { model: modelAlias, ...detail })
    setSelectedModel(profile, modelAlias)
  }

  // --- write path -----------------------------------------------------------------------

  // Atomically write the rendered config (temp file + rename, mirroring wiring.ts persist)
  // so a crash mid-write can never leave a tool with a half-written config. Returns the
  // parsed config object that was written and its checksum, or null if we declined to write.
  private writeSettings(file: SettingsFile): { parsed: unknown; checksum: string } | null {
    const format: SettingsFormat = file.format ?? 'json'
    const render = renderConfig(file)
    if (render.error || render.serialized === undefined) {
      this.warn(`  Could not parse or render ${file.path} as ${format}; leaving it unchanged. Use the manual steps above.`)
      return null
    }
    if (render.found) {
      const backup = `${file.path}.byte-bak-${Date.now()}`
      copyFileSync(file.path, backup)
      this.log(`  Backed up existing config to ${backup}`)
    }
    atomicWriteFile(file.path, render.serialized)
    this.log(`  Updated ${file.path}`)
    return { parsed: render.parsed, checksum: checksum(render.serialized) }
  }

  // --- dry-run --------------------------------------------------------------------------

  // Render the config Byte *would* write plus a unified diff against the current file, and
  // write nothing. Surfaces a parse error rather than silently overwriting an unparsable file.
  private renderDryRun(file: SettingsFile): { path: string; format: SettingsFormat; status: 'parse_error' | 'create' | 'update' | 'noop'; diff: string; rendered?: string } {
    const format: SettingsFormat = file.format ?? 'json'
    const render = renderConfig(file)
    if (render.error || render.serialized === undefined) {
      if (!this.jsonEnabled()) {
        this.log('')
        this.log(`  Cannot preview: ${file.path} does not parse/render as ${format}. Fix or remove it, then re-run.`)
      }
      return { path: file.path, format, status: 'parse_error', diff: '' }
    }
    const rendered = render.serialized
    const diff = unifiedDiff(render.before, rendered, file.path)
    const status = !render.found ? 'create' : render.before === rendered ? 'noop' : 'update'
    if (!this.jsonEnabled()) {
      this.log('')
      this.log(`  Dry run for ${file.path} (${status}); nothing was written:`)
      if (status === 'noop') {
        this.log('    already up to date.')
      } else {
        for (const line of diff.split('\n')) this.log(`    ${line}`)
      }
    }
    return { path: file.path, format, status, diff, rendered }
  }

  // --- post-write verification ----------------------------------------------------------

  // After a successful --write, send a 1-token probe THROUGH the endpoint the written config
  // points at (endpointFrom(cfg)) using the written key, proving the tool's config actually
  // reaches a live model. Skipped with --no-verify, or silently when the registry entry has
  // no endpointFrom/verifyPath (older entries fall back to today's no-verify behavior).
  private async maybeVerify(
    flags: Record<string, any>,
    integ: RegistryEntry,
    parsedConfig: unknown,
    fallbackKey: string,
    modelAlias: string,
  ): Promise<VerifyOutcome | undefined> {
    if (flags['no-verify']) return undefined
    if (typeof integ.endpointFrom !== 'function') return undefined
    const endpoint = integ.endpointFrom(parsedConfig)
    if (!endpoint) return undefined
    const byteKey = flags.key || this.optionalByteKey(flags) || fallbackKey
    const probe = await verifyWiredConfig(integ, parsedConfig, byteKey, modelAlias)
    if (this.jsonEnabled()) return probe
    if (probe.ok) {
      this.log(`  ${ui.theme.ok('✓')} verified through ${endpoint} (model: ${probe.model ?? modelAlias}, ${probe.ms}ms)`)
    } else {
      this.log(`  ${ui.theme.bad('✗')} verify failed through ${endpoint}: ${probe.reason}`)
      this.log(`     The config was written; resolve the above, then re-run \`${this.config.bin} integrate ${integ.key} --write\` or \`${this.config.bin} doctor\`.`)
    }
    return probe
  }

  private async messagesEndpointExists(base: string, byteKey: string): Promise<boolean> {
    const probe = (async () => {
      try {
        await new ByteApi(base).probeMessages(byteKey)
        return true
      } catch (err) {
        if (err instanceof ByteError) return err.status !== 404
        return false
      }
    })()
    // Never block the UX on a slow gateway; assume reachable on timeout.
    return withTimeout(probe, 4000, true)
  }

  // --- status ---------------------------------------------------------------------------

  // Auto-detect installed agents and report each as wired / unwired / parse_error / manual /
  // not-installed. Detection PARSES the tool's config and asserts the registry verifyPath key
  // points at the gateway base-url. A parse failure is reported as parse_error, never as a
  // false "unwired" (the old substring check could misreport both ways). Entries without a
  // verifyPath fall back to today's substring scan.
  private async showStatus(flags: Record<string, any>): Promise<unknown> {
    const base = this.baseUrlFrom(flags)
    const byteKey = this.optionalByteKey(flags) || ''
    const rows = detectTools().map((d) => {
      const integ = findIntegration(d.key) as RegistryEntry | undefined
      const file = integ?.build({ baseUrl: base, byteKey, modelAlias: 'auto' }).settingsFile
      let state: WireState
      if (!d.installed) state = 'not-installed'
      else if (!d.canAutoWrite || !file) state = 'manual'
      else state = this.wireState(integ as RegistryEntry, file, base)
      return { target: d.key, title: d.title, installed: d.installed, state }
    })
    if (this.jsonEnabled()) return rows
    for (const r of rows) this.log(`${r.target.padEnd(16)} ${r.title.padEnd(22)} ${r.state}`)
    return rows
  }

  // Decide wired / unwired / parse_error for one tool's config file.
  private wireState(integ: RegistryEntry, file: SettingsFile, base: string): 'wired' | 'unwired' | 'parse_error' {
    if (!existsSync(file.path)) return 'unwired'
    const format: SettingsFormat = file.format ?? 'json'
    let raw: string
    try {
      raw = readFileSync(file.path, 'utf8')
    } catch {
      // Unreadable (permissions, races): report the row as parse_error, never crash the
      // whole listing, and never claim "unwired".
      return 'parse_error'
    }
    // Parse first. A parse failure must NOT be reported as unwired.
    let parsed: unknown
    try {
      parsed = parseConfig(format, raw)
    } catch {
      return 'parse_error'
    }
    // Preferred: assert the registry's verifyPath value equals the configured gateway URL.
    if (Array.isArray(integ.verifyPath) && integ.verifyPath.length) {
      const wired = getDotted(parsed, integ.verifyPath)
      return typeof wired === 'string' && sameEndpoint(wired, base) ? 'wired' : 'unwired'
    }
    // Fallback (no verifyPath on this entry): today's substring scan (never-worse).
    return raw.toLowerCase().includes('byte') ? 'wired' : 'unwired'
  }

  private async showList(flags: Record<string, any>): Promise<unknown> {
    const targets = listIntegrations()
    const key = flags.key || this.optionalByteKey(flags)
    let messagesReady: boolean | undefined
    if (key) messagesReady = await this.messagesEndpointExists(this.baseUrlFrom(flags), key)
    const rows = targets.map((t) => ({
      target: t.key,
      title: t.title,
      compat: t.compat,
      ready: t.compat === 'openai' ? true : messagesReady,
    }))
    if (this.jsonEnabled()) return rows
    for (const r of rows) {
      const status = r.ready === undefined ? 'sign in to probe' : r.ready ? 'ready' : 'needs /v1/messages'
      this.log(`${r.target.padEnd(16)} ${r.title.padEnd(22)} ${r.compat.padEnd(10)} ${status}`)
    }
    return rows
  }
}

// --- shared helpers (pure; unit-tested directly) ----------------------------------------

export function checksum(text: string): string {
  return createHash('sha256').update(text).digest('hex')
}

// Atomic create/replace: write a sibling temp file then rename over the target. rename is
// atomic within a filesystem, so readers never observe a partial config. Shared by
// `integrate --write` and `connect --atomic`.
export function atomicWriteFile(path: string, contents: string): void {
  mkdirSync(dirname(path), { recursive: true })
  const tmp = join(dirname(path), `.byte-tmp-${process.pid}-${Date.now()}-${Math.random().toString(36).slice(2)}`)
  writeFileSync(tmp, contents)
  renameSync(tmp, path)
}

export interface RenderedConfig {
  format: SettingsFormat
  found: boolean
  error: boolean
  // The config object that would be written (parsed form), when error is false.
  parsed?: unknown
  // The serialized bytes that would be written, when error is false.
  serialized?: string
  // The current on-disk text (empty when the file does not exist).
  before: string
}

// Compute what `integrate --write` would produce for a tool: parse the existing config,
// apply the writer, and serialize. Pure (no writes). `error` is true if the existing file
// cannot be parsed or the writer/serializer throws; callers then avoid clobbering it.
//
// When the entry provides a structure-preserving raw writer (applyRaw, used by Codex's
// config.toml) we edit the existing TEXT in place instead of parse → re-serialize, so a
// user's comments/ordering/arrays survive verbatim. A null return there means "cannot patch
// unambiguously" and is surfaced as error:true so the caller prints manual steps, never a
// clobbered file.
export function renderConfig(file: SettingsFile): RenderedConfig {
  const format: SettingsFormat = file.format ?? 'json'
  const found = existsSync(file.path)
  const before = found ? safeRead(file.path) : ''
  if (typeof file.applyRaw === 'function') {
    try {
      const res = file.applyRaw(before)
      if (!res) return { format, found, error: true, before }
      return { format, found, error: false, parsed: res.parsed, serialized: res.text, before }
    } catch {
      return { format, found, error: true, before }
    }
  }
  let existing: any = {}
  if (found) {
    try {
      existing = parseConfig(format, before)
    } catch {
      return { format, found, error: true, before }
    }
  }
  try {
    const parsed = file.apply(existing)
    const serialized = stringifyConfig(format, parsed)
    return { format, found, error: false, parsed, serialized, before }
  } catch {
    return { format, found, error: true, before }
  }
}

// Read a dotted key path (e.g. ['env','ANTHROPIC_BASE_URL']) out of a parsed config object.
export function getDotted(obj: unknown, path: string[]): unknown {
  let cur: unknown = obj
  for (const key of path) {
    if (cur == null || typeof cur !== 'object') return undefined
    cur = (cur as Record<string, unknown>)[key]
  }
  return cur
}

// Compare two base-urls ignoring a trailing slash and a trailing `/v1` segment, so the
// openai (`.../v1`) and anthropic (no `/v1`) writers both match the gateway base-url.
export function sameEndpoint(a: string, b: string): boolean {
  return normalizeBase(a) === normalizeBase(b)
}

function normalizeBase(u: string): string {
  let s = String(u).trim().replace(/\/+$/, '')
  s = s.replace(/\/v1$/, '')
  return s.toLowerCase()
}

// Map a configured endpoint to the base a ByteApi should use so its hardcoded `/v1/...`
// suffixes resolve correctly: strip a trailing `/v1` (openai/embeddings configs include it;
// the anthropic config does not) so request paths never double up to `/v1/v1/...`.
export function apiBaseForCompat(_compat: string, endpoint: string): string {
  return String(endpoint).trim().replace(/\/+$/, '').replace(/\/v1$/, '')
}

// Verify a freshly-written config by probing THROUGH the endpoint it points at. Returns a
// no-op success when the entry has no endpointFrom (older entries → today's no-verify
// behavior). Shared by `integrate --write` and `connect --atomic`.
export async function verifyWiredConfig(
  integ: RegistryEntry,
  parsedConfig: unknown,
  byteKey: string,
  modelAlias: string,
): Promise<VerifyOutcome> {
  if (typeof integ.endpointFrom !== 'function') return { ok: true }
  const endpoint = integ.endpointFrom(parsedConfig)
  if (!endpoint) return { ok: true }
  const apiBase = apiBaseForCompat(integ.compat, endpoint)
  const probe = await probeEndpoint(apiBase, byteKey, integ.compat, modelAlias)
  return { ...probe, endpoint }
}

// One real 1-token call against the wired endpoint, dispatched by compat:
//   anthropic → POST /v1/messages, openai → POST /v1/chat/completions, embeddings → POST
//   /v1/embeddings. Returns the model + round-trip ms on success, or the upstream reason.
export async function probeEndpoint(
  apiBase: string,
  byteKey: string,
  compat: string,
  modelAlias: string,
): Promise<Omit<VerifyOutcome, 'endpoint'>> {
  const out = await runProbe(apiBase, byteKey, compat, modelAlias)
  // Stamp a stable code on every failure so callers can branch on it without parsing text.
  return out.ok ? out : { ...out, code: BYTE_INTEGRATION_VERIFY_FAILED }
}

async function runProbe(apiBase: string, byteKey: string, compat: string, modelAlias: string): Promise<Omit<VerifyOutcome, 'endpoint' | 'code'>> {
  const api = new ByteApi(apiBase)
  const started = Date.now()
  const model = modelAlias && modelAlias !== 'auto' ? modelAlias : 'auto'
  try {
    if (compat === 'anthropic') {
      const res = (await api.request('POST', '/v1/messages', {
        auth: byteKey,
        body: { model, max_tokens: 1, messages: [{ role: 'user', content: 'ping' }] },
      })) as { model?: string; id?: string; content?: unknown[] }
      if (res?.content || res?.id) return { ok: true, model: res?.model ?? model, ms: Date.now() - started }
      return { ok: false, reason: 'messages returned no content' }
    }
    if (compat === 'embeddings') {
      const res = (await api.request('POST', '/v1/embeddings', {
        auth: byteKey,
        body: { model, input: 'ping' },
      })) as { model?: string; data?: unknown[] }
      if (res?.data?.length) return { ok: true, model: res?.model ?? model, ms: Date.now() - started }
      return { ok: false, reason: 'embeddings returned no vectors' }
    }
    const res = (await api.request('POST', '/v1/chat/completions', {
      auth: byteKey,
      body: { model, max_tokens: 1, messages: [{ role: 'user', content: 'ping' }] },
    })) as { model?: string; id?: string; choices?: unknown[] }
    if (res?.choices?.length || res?.id) return { ok: true, model: res?.model ?? model, ms: Date.now() - started }
    return { ok: false, reason: 'chat returned no choices' }
  } catch (err) {
    return { ok: false, reason: verifyReason(err) }
  }
}

// Pull the most actionable reason out of a probe failure, formatted "CODE: reason" so the
// friendly-error layer can fold the upstream reason into its explanation.
export function verifyReason(err: unknown): string {
  if (err instanceof ByteError) {
    const reason = (err.message || '').replace(new RegExp(`^${err.code}:\\s*`, 'i'), '').trim()
    return reason && reason !== err.code ? `${err.code}: ${reason}` : err.code
  }
  if (err instanceof Error) return err.message
  return 'unreachable'
}

function safeRead(path: string): string {
  try {
    return readFileSync(path, 'utf8')
  } catch {
    return ''
  }
}

// A minimal unified diff (line granularity, full context). Enough to show a human exactly
// what --dry-run would change without pulling in a diff dependency.
export function unifiedDiff(before: string, after: string, label: string): string {
  if (before === after) return `--- ${label}\n+++ ${label}\n (no changes)`
  const a = before === '' ? [] : before.replace(/\n$/, '').split('\n')
  const b = after === '' ? [] : after.replace(/\n$/, '').split('\n')
  const out = [`--- ${label}`, `+++ ${label}`]
  const max = Math.max(a.length, b.length)
  for (let i = 0; i < max; i++) {
    const x = a[i]
    const y = b[i]
    if (x === y) {
      out.push(` ${x ?? ''}`)
    } else {
      if (x !== undefined) out.push(`-${x}`)
      if (y !== undefined) out.push(`+${y}`)
    }
  }
  return out.join('\n')
}
