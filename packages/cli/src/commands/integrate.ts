import { Args, Flags } from '@oclif/core'
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'

import { BaseCommand } from '../base'
import { ByteApi } from '../lib/api'
import { ByteError } from '../lib/errors'
import { findIntegration, listIntegrations, type SettingsFile } from '../lib/integrations'
import { detectShell, formatEnvBlock } from '../lib/shell'

export default class Integrate extends BaseCommand {
  static description = 'Wire a coding harness or SDK to Byte (Claude Code, Codex, Cursor, Cline, Aider, OpenAI/Anthropic SDK).'

  static examples = [
    '<%= config.bin %> integrate --list',
    '<%= config.bin %> integrate codex',
    '<%= config.bin %> integrate claude-code --write --preset lowest_latency',
  ]

  static args = {
    target: Args.string({ description: 'Target to wire (run --list to see all)', required: false }),
  }

  static flags = {
    list: Flags.boolean({ description: 'List supported targets and live readiness' }),
    shell: Flags.string({ description: 'Shell syntax for env output', options: ['bash', 'zsh', 'fish', 'powershell', 'cmd'] }),
    write: Flags.boolean({ description: 'Write tool config files (a timestamped .bak is kept)' }),
    yes: Flags.boolean({ char: 'y', description: 'Skip confirmation prompts' }),
    key: Flags.string({ description: 'Byte API key to use (defaults to the saved profile key)' }),
    preset: Flags.string({
      description: 'Apply this optimization preset to the org before wiring',
      options: ['balanced', 'max_savings', 'lowest_latency', 'reliability_first'],
    }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(Integrate)
    if (flags.list || !args.target) {
      return this.showList(flags)
    }

    const integ = findIntegration(args.target)
    if (!integ) {
      return this.error(`Unknown target "${args.target}". Run \`byte integrate --list\`.`, { exit: 2 })
    }

    const byteKey = flags.key || this.requireByteKey(flags)
    const base = this.baseUrlFrom(flags)
    const shell = detectShell(flags.shell)

    if (flags.preset) {
      this.requireToken(flags)
      await this.api(flags).optPatch({ default_mode: flags.preset })
    }

    if (integ.compat === 'anthropic') {
      const exists = await this.messagesEndpointExists(base, byteKey)
      if (!exists) {
        this.warn(
          `${integ.title} needs Byte's Anthropic endpoint (/v1/messages), which did not respond. ` +
            'The values below are correct once it is enabled on your gateway.',
        )
      }
    }

    const result = integ.build({ baseUrl: base, byteKey })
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
          this.writeSettings(result.settingsFile)
        } else {
          this.log('')
          this.log(`  Tip: re-run with --write to update ${result.settingsFile.path} automatically.`)
        }
      }
    } else if (flags.write && result.settingsFile) {
      this.writeSettings(result.settingsFile)
    }

    return { target: integ.key, compat: integ.compat, env: Object.fromEntries(result.env) }
  }

  private writeSettings(file: SettingsFile): void {
    let existing: any = {}
    if (existsSync(file.path)) {
      try {
        existing = JSON.parse(readFileSync(file.path, 'utf8'))
      } catch {
        existing = {}
      }
      const backup = `${file.path}.byte-bak-${Date.now()}`
      copyFileSync(file.path, backup)
      this.log(`  Backed up existing config to ${backup}`)
    }
    mkdirSync(dirname(file.path), { recursive: true })
    writeFileSync(file.path, `${JSON.stringify(file.apply(existing), null, 2)}\n`)
    this.log(`  Updated ${file.path}`)
  }

  private async messagesEndpointExists(base: string, byteKey: string): Promise<boolean> {
    try {
      await new ByteApi(base).probeMessages(byteKey)
      return true
    } catch (err) {
      // 404 means the endpoint is not deployed; any other status means it exists.
      if (err instanceof ByteError) return err.status !== 404
      return false
    }
  }

  private async showList(flags: Record<string, any>): Promise<unknown> {
    const targets = listIntegrations()
    const key = flags.key || this.optionalByteKey(flags)
    let messagesReady: boolean | undefined
    if (key) {
      messagesReady = await this.messagesEndpointExists(this.baseUrlFrom(flags), key)
    }
    const rows = targets.map((t) => ({
      target: t.key,
      title: t.title,
      compat: t.compat,
      ready: t.compat === 'openai' ? true : messagesReady,
    }))
    if (this.jsonEnabled()) return rows
    for (const r of rows) {
      const status = r.ready === undefined ? 'unknown (sign in / create a key to probe)' : r.ready ? 'ready' : 'needs /v1/messages'
      this.log(`${r.target.padEnd(14)} ${r.title.padEnd(16)} ${r.compat.padEnd(10)} ${status}`)
    }
    return rows
  }
}
