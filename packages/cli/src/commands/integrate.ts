import { Args, Flags } from '@oclif/core'
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'

import { BaseCommand } from '../base'
import { ByteApi } from '../lib/api'
import { ByteError } from '../lib/errors'
import { parseConfig, stringifyConfig } from '../lib/config-formats'
import { detectTools } from '../lib/detect'
import { findIntegration, listIntegrations, type SettingsFile } from '../lib/integrations'
import { detectShell, formatEnvBlock } from '../lib/shell'
import { interactive } from '../lib/tty'
import * as ui from '../lib/ui'
import { withTimeout } from '../lib/util'
import { addWiredTool, setSelectedModel } from '../lib/wiring'

export default class Integrate extends BaseCommand {
  static description = 'Wire a coding harness or SDK to Byte (Claude Code, Codex, opencode, Cursor, Cline, Aider, …).'

  static examples = [
    '<%= config.bin %> integrate --list',
    '<%= config.bin %> integrate opencode --write',
    '<%= config.bin %> integrate claude-code --write --model byte-2-deepseek-chat',
  ]

  static args = {
    target: Args.string({ description: 'Target to wire (run --list to see all)', required: false }),
  }

  static flags = {
    list: Flags.boolean({ description: 'List supported targets and live readiness' }),
    status: Flags.boolean({ description: 'Show installed tools and whether each is wired / unwired / manual' }),
    shell: Flags.string({ description: 'Shell syntax for env output', options: ['bash', 'zsh', 'fish', 'powershell', 'cmd'] }),
    write: Flags.boolean({ description: 'Write tool config files (a timestamped .bak is kept)' }),
    yes: Flags.boolean({ char: 'y', description: 'Skip confirmation prompts' }),
    key: Flags.string({ description: 'Byte API key to use (defaults to the saved profile key)' }),
    model: Flags.string({ description: 'Model to wire (default: auto — Byte routes to your enabled model)' }),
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

    const integ = findIntegration(target)
    if (!integ) return this.error(`Unknown target "${target}". Run \`${this.config.bin} integrate --list\`.`, { exit: 2 })

    const byteKey = flags.key || this.requireByteKey(flags)
    const base = this.baseUrlFrom(flags)
    const shell = detectShell(flags.shell)
    const modelAlias = flags.model || 'auto'

    if (flags.preset) {
      this.requireToken(flags)
      await this.api(flags).optPatch({ default_mode: flags.preset })
    }

    if (integ.compat === 'anthropic') {
      const exists = await this.messagesEndpointExists(base, byteKey)
      if (!exists) {
        this.warn(`${integ.title} needs Byte's Anthropic endpoint (/v1/messages). The values below are correct once it is enabled.`)
      }
    }

    const result = integ.build({ baseUrl: base, byteKey, modelAlias })
    if (!this.jsonEnabled()) {
      this.log(`Integrating ${integ.title} (${integ.compat}-compatible):`)
      this.log('')
      for (const line of result.instructions) this.log(`  ${line}`)
      if (result.env.length) {
        this.log('')
        this.log('  Environment:')
        for (const line of formatEnvBlock(shell, result.env).split('\n')) this.log(`    ${line}`)
      }
      if (result.settingsFile) {
        if (flags.write) {
          if (this.writeSettings(result.settingsFile)) this.recordWiring(flags, integ.key, modelAlias)
        } else {
          this.log('')
          this.log(`  Tip: re-run with --write to update ${result.settingsFile.path} automatically.`)
        }
      }
    } else if (flags.write && result.settingsFile) {
      if (this.writeSettings(result.settingsFile)) this.recordWiring(flags, integ.key, modelAlias)
    }

    return { target: integ.key, compat: integ.compat, model: modelAlias, env: Object.fromEntries(result.env) }
  }

  // Remember what we wired (and the model) so `byte sync` can re-apply on key/model changes.
  private recordWiring(flags: Record<string, any>, key: string, modelAlias: string): void {
    const profile = this.profileFrom(flags)
    addWiredTool(profile, key)
    setSelectedModel(profile, modelAlias)
  }

  private writeSettings(file: SettingsFile): boolean {
    const format = file.format ?? 'json'
    let existing: any = {}
    if (existsSync(file.path)) {
      try {
        existing = parseConfig(format, readFileSync(file.path, 'utf8'))
      } catch {
        this.warn(`  Could not parse ${file.path} as ${format} — leaving it unchanged. Use the manual steps above.`)
        return false
      }
      const backup = `${file.path}.byte-bak-${Date.now()}`
      copyFileSync(file.path, backup)
      this.log(`  Backed up existing config to ${backup}`)
    }
    let serialized: string
    try {
      serialized = stringifyConfig(format, file.apply(existing))
    } catch {
      this.warn(`  Could not render ${file.path} as ${format} — use the manual steps above.`)
      return false
    }
    mkdirSync(dirname(file.path), { recursive: true })
    writeFileSync(file.path, serialized)
    this.log(`  Updated ${file.path}`)
    return true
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

  // Auto-detect installed agents and report each as wired / unwired / manual / not-installed,
  // so a user can see at a glance what `byte connect` will (or did) configure.
  private async showStatus(flags: Record<string, any>): Promise<unknown> {
    const base = this.baseUrlFrom(flags)
    const byteKey = this.optionalByteKey(flags) || ''
    const rows = detectTools().map((d) => {
      let wired = false
      const integ = findIntegration(d.key)
      const file = integ?.build({ baseUrl: base, byteKey, modelAlias: 'auto' }).settingsFile
      if (file && existsSync(file.path)) {
        try {
          wired = readFileSync(file.path, 'utf8').toLowerCase().includes('byte')
        } catch {
          wired = false
        }
      }
      const state = !d.installed ? 'not-installed' : !d.canAutoWrite ? 'manual' : wired ? 'wired' : 'unwired'
      return { target: d.key, title: d.title, installed: d.installed, state }
    })
    if (this.jsonEnabled()) return rows
    for (const r of rows) this.log(`${r.target.padEnd(16)} ${r.title.padEnd(22)} ${r.state}`)
    return rows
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
