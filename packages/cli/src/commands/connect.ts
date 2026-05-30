import { Flags } from '@oclif/core'

import { BaseCommand } from '../base'
import { detectTools } from '../lib/detect'

export default class Connect extends BaseCommand {
  static description = 'Detect installed coding agents and wire every one Byte can auto-configure — in one shot.'

  static examples = [
    '<%= config.bin %> connect',
    '<%= config.bin %> connect --all --write',
    '<%= config.bin %> connect --only opencode,codex',
  ]

  static flags = {
    model: Flags.string({ description: 'Model to wire (default: auto — Byte routes to your enabled model)' }),
    preset: Flags.string({
      description: 'Optimization preset to apply before wiring',
      options: ['maximum', 'balanced', 'max_savings', 'lowest_latency', 'reliability_first'],
    }),
    only: Flags.string({ description: 'Comma-separated subset of tool keys to wire' }),
    all: Flags.boolean({ description: 'Wire every detected auto-configurable tool (this is the default)' }),
    write: Flags.boolean({ description: 'Write tool config files (the default for connect)' }),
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
        if (manual.length) this.log(`Installed but manual: ${manual.join(', ')} — run \`${bin} integrate <tool>\`.`)
        else this.log(`Install one (e.g. opencode) or wire manually with \`${bin} integrate --list\`.`)
      }
      return { wired: [], manual }
    }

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
      this.log(`Connected ${wired.length} tool(s): ${wired.join(', ')}  ✓ gateway verified (model: ${model}).`)
    } else {
      this.log(`Wired ${wired.length} tool(s): ${wired.join(', ')} — gateway smoke test did not pass: ${probe.reason}.`)
      this.log(`Resolve that, then confirm with \`${bin} run "hi"\` or \`${bin} doctor\`.`)
    }
    if (manual.length) this.log(`Manual setup needed for: ${manual.join(', ')} — run \`${bin} integrate <tool>\`.`)
    this.log(`Export the Byte key in your shell (see \`${bin} env\`) and start coding.`)
    return { wired, manual, model, verified: probe.ok }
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
      const reason = code.includes('NOT_CONFIGURED') ? `no model enabled yet — run \`${this.config.bin} setup\` or enable a model` : `POST /v1/chat/completions model=auto failed (${code})`
      return { ok: false, reason }
    }
  }
}
