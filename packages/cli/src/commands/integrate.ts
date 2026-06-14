import { Args, Flags } from '@oclif/core'
import { createHash } from 'node:crypto'
import { chmodSync, copyFileSync, existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'

import { BaseCommand } from '../base'
import { ByteApi } from '../lib/api'
import { getProfileByteKey } from '../lib/credentials'
import { ByteError } from '../lib/errors'
import { parseConfig, stringifyConfig, type SettingsFormat } from '../lib/config-formats'
import { detectTools } from '../lib/detect'
import { findIntegration, listIntegrations, type Integration, type SettingsFile } from '../lib/integrations'
import { classifyModel, type ModelModality } from '../lib/providers'
import { deriveScope, type ScopeIdentity } from '../lib/scope'
import { detectShell, formatEnvBlock, profilePathFor, Shell, upsertManagedBlock } from '../lib/shell'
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

// BV-014: exit code set when a post-write verify probe (standard or agentic) fails. The config
// was still written, so we don't throw; we stamp this on process.exitCode so a script sees the
// failure. 6 is the CLI's gateway/native-failure class.
export const INTEGRATE_VERIFY_EXIT = 6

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

// Outcome of the M agentic probe: did the model stream a tool call that reassembled to valid
// JSON and reach a terminal finish_reason. ms is the round-trip; toolName/arguments are the
// reassembled call when ok.
export interface AgenticVerifyOutcome {
  ok: boolean
  model?: string
  ms?: number
  reason?: string
  code?: string
  // The tool the model chose + its reassembled JSON arguments object (when ok).
  toolName?: string
  arguments?: unknown
  // The terminal finish_reason the stream ended on (e.g. tool_calls / stop / length).
  finishReason?: string
}

// A freshly minted per-(tool, workspace) Byte key (K2 scope-identity). `key` is the
// secret used to wire the tool; the prefix/id/scope are surfaced for the manifest + JSON.
interface MintedScopedKey {
  key: string
  keyId?: number
  keyPrefix: string
  scope: ScopeIdentity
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
    'verify-agentic': Flags.boolean({
      description:
        'Run a fuller agentic probe after wiring: a streaming completion with a tiny tool schema (tool_choice auto) that asserts the tool-call delta reassembles to valid JSON and the stream reaches a terminal finish_reason. Catches a non-chat / reasoning_effort / max_tokens-broken model at setup, not in the editor.',
    }),
    yes: Flags.boolean({ char: 'y', description: 'Skip confirmation prompts' }),
    key: Flags.string({ description: 'Byte API key to use (defaults to the saved profile key)' }),
    'scoped-key': Flags.boolean({
      description:
        'Mint a fresh per-(tool, workspace) Byte key for this integration and wire that key, so the gateway can attribute usage to this exact tool + repo. Requires --write and being signed in. Ignored when --key is given.',
    }),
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
        const installed = new Set(detectTools().filter((d) => d.installed).map((d) => d.key))
        const all = listIntegrations()
        const ordered = [
          ...all.filter((i) => installed.has(i.key)).map((i) => ({ value: i.key, label: `${i.title} (detected)`, hint: i.compat })),
          ...all.filter((i) => !installed.has(i.key)).map((i) => ({ value: i.key, label: i.title, hint: i.compat })),
        ]
        target = await ui.searchSelect<string>({
          message: 'Connect which tool? (type to filter)',
          options: ordered,
          initialValue: ordered[0]?.value,
        })
      } else {
        return this.showList(flags)
      }
    }

    const integ = findIntegration(target) as RegistryEntry | undefined
    if (!integ) return this.error(`Unknown target "${target}". Run \`${this.config.bin} integrate --list\`.`, { exit: 2 })

    const base = this.baseUrlFrom(flags)
    const shell = detectShell(flags.shell)
    const modelAlias = flags.model || 'auto'
    const dryRun = Boolean(flags['dry-run'])

    // P: validate the requested model before wiring. A non-chat alias (image/embedding/
    // realtime/…) cannot serve the completions a coding tool sends, and the BYTE-2/3 quirk
    // families (gpt-5 reasoning_effort floor, small output-token caps) silently reshape a
    // request server-side. Surface both as warnings (never block: an unknown alias defaults
    // to chat and `auto` is always fine), so a broken default is caught here, not in the editor.
    if (!this.jsonEnabled() && modelAlias && modelAlias !== 'auto') {
      for (const w of modelWiringWarnings(modelAlias)) this.warn(w)
    }

    if (flags.preset && !dryRun) {
      await this.requireToken(flags)
      await this.api(flags).optPatch({ default_mode: flags.preset })
    }

    // Resolve the key to wire. An explicit --key always wins. Otherwise, with
    // --scoped-key + --write, mint a fresh per-(tool, workspace) key whose stored profile
    // carries the {tool, workspace} scope so the gateway can attribute this tool's traffic
    // precisely; without --scoped-key (or in dry-run) we reuse the saved profile key
    // exactly as before, so the default path is byte-identical to today (never-worse).
    let byteKey = flags.key || this.wiringByteKey(flags)
    let minted: MintedScopedKey | undefined
    if (!flags.key && flags['scoped-key'] && flags.write && !dryRun) {
      minted = await this.mintScopedKey(flags, integ.key, modelAlias)
      byteKey = minted.key
    }

    if (integ.compat === 'anthropic' && !dryRun) {
      const exists = await this.messagesEndpointExists(base, byteKey)
      if (!exists) {
        this.warn(`${integ.title} needs Byte's Anthropic endpoint (/v1/messages). The values below are correct once it is enabled.`)
      }
    }

    const result = integ.build({ baseUrl: base, byteKey, modelAlias })
    const jsonOut: Record<string, unknown> = { target: integ.key, compat: integ.compat, model: modelAlias, env: Object.fromEntries(result.env) }
    if (minted) {
      // Report the scope + the new key's prefix (never the secret) so a machine consumer
      // can record which scoped key now backs this tool.
      jsonOut.scoped_key = { scope: minted.scope, key_prefix: minted.keyPrefix, key_id: minted.keyId }
    }

    if (!this.jsonEnabled()) {
      this.log(`Integrating ${integ.title} (${integ.compat}-compatible):`)
      this.log('')
      if (minted) {
        this.log(`  Minted a scoped key for this tool + workspace (${minted.scope.tool} @ ${minted.scope.workspace}); the values below use it.`)
        this.log('')
      }
      for (const line of result.instructions) this.log(`  ${line}`)
      if (result.env.length) {
        this.log('')
        this.log('  Environment:')
        for (const line of formatEnvBlock(shell, result.env).split('\n')) this.log(`    ${line}`)
      }
    }

    // BV-014: a failed post-write probe must NOT report success. We collect the verify
    // outcome(s), still emit the JSON / human output (the config WAS written), and stamp a
    // non-zero exit code at the end so a script gating on the exit status sees the failure
    // instead of a misleading 0. We don't throw, so `jsonOut.verify` is still returned for a
    // machine consumer to read the precise reason/code.
    const verifyOutcomes: Array<{ ok: boolean } | undefined> = []
    if (result.settingsFile) {
      if (dryRun) {
        const plan = this.renderDryRun(result.settingsFile)
        jsonOut.dryRun = plan
      } else if (flags.write) {
        const written = this.writeSettings(result.settingsFile)
        if (written) {
          this.recordWiring(flags, integ.key, modelAlias, { path: result.settingsFile.path, baseUrl: base, checksum: written.checksum })
          const verify = await this.maybeVerify(flags, integ, written.parsed, byteKey, modelAlias)
          if (verify) {
            jsonOut.verify = verify
            verifyOutcomes.push(verify)
          }
        }
      } else if (!this.jsonEnabled()) {
        this.log('')
        this.log(`  Tip: re-run with --write to update ${result.settingsFile.path} automatically (or --dry-run to preview).`)
      }
    }

    // Zero-friction env: tools that read their key from the environment (codex-style
    // env_key wiring) get an idempotent managed block in the shell profile, so a fresh
    // terminal works without a manual export. cmd has no profile file; the printed
    // instructions stay the path there. Best-effort - a read-only profile never fails
    // the integrate the user asked for.
    if (flags.write && !dryRun && result.env.length) {
      const profile = this.writeManagedEnvBlock(shell, result.env as Array<[string, string]>)
      if (profile) {
        jsonOut.profile = profile
        if (!this.jsonEnabled()) {
          this.log('')
          this.log(`  Wrote the Byte env block to ${profile.path} (open a new shell, or source it now).`)
        }
      }
    }

    // M: a fuller agentic round-trip through Byte's OpenAI-compatible endpoint. Streams a
    // completion with a tiny tool schema (tool_choice auto) and asserts the model returns a
    // tool_calls delta that reassembles to valid JSON and the stream reaches a terminal
    // finish_reason. This is the contract a coding harness actually depends on, so a model
    // that can't stream tool calls (or a reasoning_effort/max_tokens-broken family) is caught
    // here rather than failing silently the first time the editor calls a tool.
    if (flags['verify-agentic'] && !dryRun) {
      const agentic = await this.verifyAgentic(flags, base, byteKey, modelAlias)
      jsonOut.verifyAgentic = agentic
      verifyOutcomes.push(agentic)
    }

    // BV-014: reflect a failed verify in the exit code. process.exitCode is honored by oclif on
    // a normal return, so the JSON/human output above is still emitted while a script sees a
    // non-zero status.
    const exit = verifyExitCode(verifyOutcomes)
    if (exit !== undefined) {
      jsonOut.verifyFailed = true
      process.exitCode = exit
    }

    return jsonOut
  }

  // Upsert the marker-fenced Byte env block into the interactive shell profile. The user's
  // own profile content (and its file mode) is preserved; only the fenced region is Byte's.
  private writeManagedEnvBlock(shell: Shell, vars: Array<[string, string]>): { path: string } | undefined {
    const path = profilePathFor(shell)
    if (!path) return undefined
    try {
      const before = existsSync(path) ? readFileSync(path, 'utf8') : ''
      const next = upsertManagedBlock(before, shell, vars)
      if (next !== before) {
        mkdirSync(dirname(path), { recursive: true })
        writeFileSync(path, next)
      }
      return { path }
    } catch {
      return undefined
    }
  }

  // Drive one streaming tool-call probe and render its verdict. The endpoint mirrors the
  // gateway base (openai-compatible /v1/chat/completions, the path every wired tool uses).
  private async verifyAgentic(flags: Record<string, any>, base: string, byteKey: string, modelAlias: string): Promise<AgenticVerifyOutcome> {
    const api = this.api(flags)
    const outcome = await probeAgentic(api, byteKey, modelAlias)
    if (this.jsonEnabled()) return outcome
    if (outcome.ok) {
      const bits = [
        `tool ${ui.theme.ok(outcome.toolName ?? 'call')} reassembled`,
        `finish_reason ${outcome.finishReason}`,
        `${outcome.ms}ms`,
      ]
      this.log(`  ${ui.theme.ok('✓')} agentic round-trip ok through ${base} (model: ${outcome.model ?? modelAlias}; ${bits.join(', ')})`)
    } else {
      this.log(`  ${ui.theme.bad('✗')} agentic verify failed through ${base}: ${outcome.reason}`)
      this.log(`     This model may not support streaming tool calls as a coding-tool default. Pick a chat model with tool support, or re-run \`${this.config.bin} doctor\`.`)
    }
    return outcome
  }

  // Remember what we wired (key, model, path, base-url, checksum) so `bytevion sync` can
  // reconcile + re-verify on key/model changes instead of blindly re-running.
  private recordWiring(flags: Record<string, any>, key: string, modelAlias: string, detail: { path: string; baseUrl: string; checksum: string }): void {
    const profile = this.profileFrom(flags)
    addWiredTool(profile, key, { model: modelAlias, ...detail })
    setSelectedModel(profile, modelAlias)
  }

  // K2 scope-identity: mint a per-(tool, workspace) Byte key and stamp the {tool,
  // workspace} scope into its optimization_overrides_json (via createClientKey), so the
  // gateway's _apply_key_profile injects the scope on this tool's requests. Requires a
  // control token (key creation is a control-plane call); the preset carries onto the new
  // key too. The idempotency key is derived from the scope so a retried integrate returns
  // the same key instead of minting duplicates for the same tool + repo.
  private async mintScopedKey(flags: Record<string, any>, tool: string, modelAlias: string): Promise<MintedScopedKey> {
    await this.requireToken(flags)
    const scope = deriveScope(tool)
    const name = `${tool}@${scope.workspace}`
    const idem = createHash('sha256').update(`scoped-key:${this.profileFrom(flags)}:${name}`).digest('hex')
    let res: any
    try {
      res = await this.api(flags).createClientKey(
        { name, preset: flags.preset, scope: { ...scope, model: modelAlias } },
        idem,
      )
    } catch (err) {
      // Never fail the whole integration on a mint hiccup; surface a precise reason and
      // let the caller fall back to the saved profile key (handled by the thrown error).
      const reason = err instanceof ByteError ? err.message : err instanceof Error ? err.message : 'unknown error'
      throw new ByteError(`Could not mint a scoped key (${reason}). Re-run without --scoped-key to wire your saved key.`, 'BYTE_SCOPED_KEY_MINT_FAILED', 5)
    }
    const secret = typeof res?.key === 'string' ? res.key : ''
    if (!secret) {
      throw new ByteError('The server did not return a key secret for the scoped key.', 'BYTE_SCOPED_KEY_MINT_FAILED', 5)
    }
    return {
      key: secret,
      keyId: res?.record?.id,
      keyPrefix: typeof res?.record?.key_prefix === 'string' ? res.record.key_prefix : '',
      scope,
    }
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
    const byteKey = flags.key || getProfileByteKey(this.profileFrom(flags)) || this.optionalByteKey(flags) || fallbackKey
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

// BV-014: decide the process exit code from the post-write verify outcome(s). If ANY probe
// (standard or agentic) failed, return the non-zero verify-failure code so a script sees the
// failure; otherwise undefined (leave the exit code untouched -> success). Pure + exported so the
// "verify failed -> non-zero exit" contract is tested without instantiating the oclif command.
// The OLD behavior printed `✗ verify failed …` but still exited 0, masking a broken wiring.
export function verifyExitCode(outcomes: Array<{ ok: boolean } | undefined>): number | undefined {
  const anyFailed = outcomes.some((o) => o != null && o.ok === false)
  return anyFailed ? INTEGRATE_VERIFY_EXIT : undefined
}

// Atomic create/replace: write a sibling temp file then rename over the target. rename is
// atomic within a filesystem, so readers never observe a partial config. Shared by
// `integrate --write` and `connect --atomic`.
//
// BV-009: these config files routinely hold a raw `byte_sk_live_` gateway key, so the temp file
// is created mode 0600 (owner-only). The default umask left it 0644 (world-readable) on a
// multi-user host, exposing the key to other local users. The rename preserves the temp's mode,
// so the final config is 0600 too; we also chmod the destination explicitly to retighten it when
// we replaced a pre-existing file that may already have been created world-readable.
// BV-074: on any throw between create and rename the temp file is unlinked in a finally block, so
// a failed write never strews a `.byte-tmp-*` file (which would also carry the plaintext key).
export function atomicWriteFile(path: string, contents: string): void {
  mkdirSync(dirname(path), { recursive: true })
  const tmp = join(dirname(path), `.byte-tmp-${process.pid}-${Date.now()}-${Math.random().toString(36).slice(2)}`)
  let renamed = false
  try {
    writeFileSync(tmp, contents, { mode: 0o600 })
    renameSync(tmp, path)
    renamed = true
    // Retighten the destination: a file that already existed may have been 0644, and on some
    // platforms an existing inode's mode is what survives a rename-over. chmod is best-effort
    // (a filesystem without POSIX modes, e.g. some Windows volumes, simply no-ops/throws, which
    // we swallow rather than fail the write the user asked for).
    try {
      chmodSync(path, 0o600)
    } catch {
      /* best-effort: platform without POSIX modes */
    }
  } finally {
    if (!renamed) {
      try {
        rmSync(tmp, { force: true })
      } catch {
        /* best-effort: nothing else we can do on cleanup */
      }
    }
  }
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

// --- M: agentic (streaming tool-call) verification --------------------------------------

// The one tiny tool we ask the model to call. A single required string arg keeps the schema
// trivial while still exercising the full tool-call delta path (name + streamed JSON args).
export const AGENTIC_PROBE_TOOL = {
  type: 'function',
  function: {
    name: 'byte_echo',
    description: 'Echo a short status string back. Used only to verify tool calling works.',
    parameters: {
      type: 'object',
      properties: { status: { type: 'string', description: 'A one-word status, e.g. "ok".' } },
      required: ['status'],
    },
  },
} as const

// Minimal slice of a streaming tool-call accumulator: the chosen function name and the
// concatenated argument fragments, one per distinct call so parallel tool calls stay separate.
// OpenAI-style streaming sends the name once then streams `arguments` in pieces. `index` is the
// delta index when the stream gave one, else an arrival ordinal (see accumulateToolCalls).
interface ToolCallAccumulator {
  index: number
  name: string
  args: string
}

// Reassemble the streamed tool_calls deltas across SSE chunks. Each chunk's
// choices[].delta.tool_calls[] carries an OPTIONAL index, an optional function.name, and an
// optional function.arguments fragment; we concatenate fragments per call. Returns the
// accumulators in arrival order. Pure so it is unit-testable without a live stream.
//
// Not every provider path stamps `index` (the gateway drops it on Gemini and buffered-Anthropic
// tool-call deltas). Keying index-less deltas on a constant collapsed parallel calls into one
// corrupt-JSON blob, so we degrade gracefully: index when present, else the call id, else a
// boundary counter that advances on each fresh function.name (argument-only fragments append to
// the call in flight). `ord` is a stable insertion ordinal for ordering across all three paths.
export function accumulateToolCalls(chunks: any[]): ToolCallAccumulator[] {
  const byKey = new Map<string, ToolCallAccumulator & { ord: number }>()
  let ord = 0
  let bareKey: string | undefined // current argument-only bucket when neither index nor id is given
  for (const chunk of chunks) {
    const choices = Array.isArray(chunk?.choices) ? chunk.choices : []
    for (const choice of choices) {
      const calls = choice?.delta?.tool_calls
      if (!Array.isArray(calls)) continue
      for (const tc of calls) {
        const fn = tc?.function ?? {}
        const hasName = typeof fn.name === 'string' && fn.name !== ''
        let key: string
        if (typeof tc?.index === 'number') {
          key = `i:${tc.index}`
        } else if (typeof tc?.id === 'string' && tc.id !== '') {
          key = `d:${tc.id}`
        } else {
          // No index and no id: a fresh name starts a new call; otherwise this is a
          // continuation of the call we last opened.
          if (hasName || bareKey === undefined) bareKey = `b:${ord}`
          key = bareKey
        }
        let acc = byKey.get(key)
        if (!acc) {
          acc = { index: ord, name: '', args: '', ord }
          byKey.set(key, acc)
          ord += 1
        }
        if (hasName) acc.name = fn.name
        if (typeof fn.arguments === 'string') acc.args += fn.arguments
      }
    }
  }
  return [...byKey.values()].sort((a, b) => a.ord - b.ord).map(({ index, name, args }) => ({ index, name, args }))
}

// Pull the terminal finish_reason from the collected chunks (the last non-empty one wins).
export function terminalFinishReason(chunks: any[]): string | undefined {
  let reason: string | undefined
  for (const chunk of chunks) {
    const choices = Array.isArray(chunk?.choices) ? chunk.choices : []
    for (const choice of choices) {
      if (typeof choice?.finish_reason === 'string' && choice.finish_reason) reason = choice.finish_reason
    }
  }
  return reason
}

// The minimal streamChat contract this command depends on (provided by CLI-INFRA on ByteApi):
// an async SSE generator over /v1/chat/completions that yields parsed chat-completion chunks.
interface StreamChatCapable {
  streamChat(byteKey: string, body: Record<string, unknown>): AsyncGenerator<any>
}

// Drive ONE streaming completion that offers the probe tool with tool_choice auto, collect
// the chunks, and decide the verdict: the stream must (a) reassemble at least one tool call
// whose arguments parse as a JSON object and (b) end on a terminal finish_reason. A model
// that streams no tool call, emits unparsable argument JSON, or never terminates fails the
// probe with an actionable reason. Any transport/gateway error is surfaced as the reason.
export async function probeAgentic(api: StreamChatCapable, byteKey: string, modelAlias: string): Promise<AgenticVerifyOutcome> {
  const model = modelAlias && modelAlias !== 'auto' ? modelAlias : 'auto'
  const body: Record<string, unknown> = {
    model,
    stream: true,
    max_tokens: 256,
    messages: [
      { role: 'system', content: 'You are a tool-calling agent. When asked to report status, call the byte_echo tool with status "ok".' },
      { role: 'user', content: 'Report your status by calling the byte_echo tool.' },
    ],
    tools: [AGENTIC_PROBE_TOOL],
    tool_choice: 'auto',
  }
  const started = Date.now()
  const chunks: any[] = []
  let streamedModel: string | undefined
  try {
    for await (const chunk of api.streamChat(byteKey, body)) {
      chunks.push(chunk)
      if (typeof chunk?.model === 'string' && chunk.model) streamedModel = chunk.model
    }
  } catch (err) {
    return { ok: false, reason: verifyReason(err), code: BYTE_INTEGRATION_VERIFY_FAILED, ms: Date.now() - started }
  }
  const ms = Date.now() - started
  const finishReason = terminalFinishReason(chunks)
  const calls = accumulateToolCalls(chunks)
  if (calls.length === 0) {
    return {
      ok: false,
      model: streamedModel,
      ms,
      finishReason,
      reason: 'the model returned no tool call (it may not support tool calling, or chose not to call one)',
      code: BYTE_INTEGRATION_VERIFY_FAILED,
    }
  }
  // The first tool call must reassemble to a valid JSON object. An empty args string is valid
  // JSON-wise only if the model sent `{}`; a partial/garbled stream fails here.
  const first = calls[0]
  let parsed: unknown
  try {
    parsed = JSON.parse(first.args === '' ? '{}' : first.args)
  } catch {
    return {
      ok: false,
      model: streamedModel,
      ms,
      finishReason,
      toolName: first.name || undefined,
      reason: `the tool-call arguments did not reassemble to valid JSON (got ${truncateForReason(first.args)})`,
      code: BYTE_INTEGRATION_VERIFY_FAILED,
    }
  }
  if (!finishReason) {
    return {
      ok: false,
      model: streamedModel,
      ms,
      toolName: first.name || undefined,
      arguments: parsed,
      reason: 'the stream ended without a terminal finish_reason (it may have been truncated mid-flight)',
      code: BYTE_INTEGRATION_VERIFY_FAILED,
    }
  }
  return { ok: true, model: streamedModel, ms, toolName: first.name || undefined, arguments: parsed, finishReason }
}

function truncateForReason(s: string): string {
  const t = s.replace(/\s+/g, ' ').trim()
  return t.length > 60 ? `${t.slice(0, 60)}…` : t || '<empty>'
}

// --- P: model-modality + quirk-family warnings ------------------------------------------

// Reasoning families whose accepted reasoning_effort vocabulary is restricted by the
// provider. gpt-5* rejects `minimal` (Byte clamps it to `low`); o-series keeps `minimal`.
// Matching is on the alias/model id substring after stripping a leading byte alias prefix.
const REASONING_EFFORT_QUIRK = [
  { test: (id: string) => /\bgpt-5\b|gpt-5[-.]/.test(id), note: 'gpt-5 rejects reasoning_effort "minimal"; Byte clamps it to "low" so requests still succeed.' },
]

// Output-token caps that are small enough that a large max_tokens will be clamped by the
// gateway (BYTE-3). Informational only: the call still succeeds at the capped length.
const OUTPUT_CAP_QUIRK: Array<{ test: (id: string) => boolean; cap: number }> = [
  { test: (id: string) => /gpt-4o(-mini)?\b/.test(id), cap: 16384 },
  { test: (id: string) => /gpt-4\.1\b/.test(id), cap: 32768 },
  { test: (id: string) => /gpt-4-turbo\b/.test(id), cap: 4096 },
  { test: (id: string) => /gpt-3\.5\b/.test(id), cap: 4096 },
  { test: (id: string) => /\bgpt-4\b/.test(id), cap: 8192 },
]

// Normalize a Byte alias / model ref to the underlying model id for family matching: drop a
// leading `byte-<n>-` or `byte-` prefix so `byte-2-gpt-5-mini` matches the gpt-5 family.
function bareModelId(modelRef: string): string {
  return String(modelRef)
    .toLowerCase()
    .replace(/^byte-\d+-/, '')
    .replace(/^byte-/, '')
}

// Classify a Byte alias / model ref the way the picker does, so integrate/add can flag a
// non-chat default before wiring. The alias is all we have at wire time, so we classify on
// it (and on the bare model id); never-worse: an unrecognized id resolves to chat.
export function modalityOfRef(modelRef: string): ModelModality {
  return classifyModel({ byte_alias: modelRef, model_id: bareModelId(modelRef) })
}

// The BYTE-2/3 quirk-family advisories for a model ref (reasoning_effort vocab + output-token
// cap). Pure + exported so it is unit-testable and shared by integrate + providers add.
export function modelQuirkWarnings(modelRef: string): string[] {
  const id = bareModelId(modelRef)
  const out: string[] = []
  for (const q of REASONING_EFFORT_QUIRK) if (q.test(id)) out.push(q.note)
  for (const q of OUTPUT_CAP_QUIRK) {
    if (q.test(id)) {
      out.push(`${modelRef} caps output at ~${q.cap} tokens; Byte clamps a larger max_tokens to that cap (the call still succeeds).`)
      break
    }
  }
  return out
}

// All wire-time advisories for a model ref: a non-chat modality warning (it can't serve the
// completions a coding tool sends) plus the quirk-family notes. Used by integrate + add.
export function modelWiringWarnings(modelRef: string): string[] {
  const out: string[] = []
  const modality = modalityOfRef(modelRef)
  if (modality !== 'chat') {
    out.push(`${modelRef} looks like a ${modality} model, not a chat model; it will not serve the chat completions a coding tool sends.`)
  }
  out.push(...modelQuirkWarnings(modelRef))
  return out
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
