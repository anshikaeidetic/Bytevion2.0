import { Flags } from '@oclif/core'

import { BaseCommand } from '../base'
import { deviceLogin } from '../lib/auth'
import { getByteKey, getToken, setByteKey } from '../lib/credentials'
import { PROVIDER_PRESETS, findPreset } from '../lib/providers'
import { interactive } from '../lib/tty'
import * as ui from '../lib/ui'

export default class Setup extends BaseCommand {
  static description = 'Guided setup: sign in, connect a provider, create a Byte key, and wire a tool.'

  static aliases = ['init', 'onboard']

  static examples = ['<%= config.bin %> setup', '<%= config.bin %> setup --provider deepseek --provider-key sk-... --connect opencode --json']

  static flags = {
    provider: Flags.string({ description: 'Provider preset id (openai, deepseek, anthropic, …)' }),
    'provider-key': Flags.string({ description: 'Upstream provider API key', env: 'BYTE_PROVIDER_KEY' }),
    'provider-base-url': Flags.string({ description: 'Custom provider base URL (for --provider custom)' }),
    mode: Flags.string({ description: 'Gateway mode override (byte_compatible/byte_messages/byte_generative)' }),
    preset: Flags.string({
      description: 'Optimization preset',
      options: ['balanced', 'max_savings', 'lowest_latency', 'reliability_first'],
      default: 'balanced',
    }),
    'key-name': Flags.string({ description: 'Name for the Byte key', default: 'cli' }),
    'skip-provider': Flags.boolean({ description: 'Skip connecting a provider' }),
    connect: Flags.string({ description: 'Tool to wire after setup (e.g. opencode, codex)' }),
  }

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Setup)
    const profile = this.profileFrom(flags)
    const base = this.baseUrlFrom(flags)

    if (this.jsonEnabled() || !interactive()) {
      return this.runNonInteractive(flags, profile, base)
    }

    await ui.intro(ui.banner())

    // 1) Sign in
    let token = getToken(profile)
    const api = this.api(flags)
    if (token) {
      try {
        const me: any = await api.me()
        await ui.log.info(`Signed in as ${me.user?.email ?? 'you'}`)
      } catch {
        token = undefined
      }
    }
    if (!token) {
      await deviceLogin({ baseUrl: base, profile })
    }

    // 2) Connect a provider
    let chosenAlias: string | undefined
    if (!flags['skip-provider']) {
      const existing: any = await api.providersList().catch(() => ({ connections: [] }))
      const conns: any[] = existing.connections ?? (Array.isArray(existing) ? existing : [])
      let addNew = true
      if (conns.length) {
        addNew = (await ui.select<string>({
          message: 'Provider',
          options: [
            { value: 'existing', label: `Use existing connection (${conns.length})` },
            { value: 'new', label: 'Connect a new provider' },
          ],
        })) === 'new'
      }
      if (addNew) {
        chosenAlias = await this.connectProvider(api, flags)
      }
    }

    // 3) Create a Byte key
    let byteKey = getByteKey(profile)
    if (!byteKey) {
      const name = await ui.text({ message: 'Name this Byte key', defaultValue: flags['key-name'] || 'cli' })
      const res: any = await api.keysCreate({ name: name || 'cli', preset: flags.preset })
      const created = String(res.key)
      setByteKey(profile, created)
      await ui.revealSecret('Your Byte API key', created)
    }

    // 4) Optimization preset
    await api.optPatch({ default_mode: flags.preset }).catch(() => undefined)
    await ui.log.success(`Optimizations: ${flags.preset} preset applied`)

    // 5) Connect a tool
    const connect = await ui.select<string>({
      message: 'Connect a coding tool now?',
      options: [
        { value: 'skip', label: 'Skip for now' },
        { value: 'opencode', label: 'opencode' },
        { value: 'claude-code', label: 'Claude Code' },
        { value: 'codex', label: 'Codex CLI' },
        { value: 'cursor', label: 'Cursor' },
        { value: 'cline', label: 'Cline' },
        { value: 'aider', label: 'Aider' },
      ],
    })
    if (connect !== 'skip') {
      const argv = [connect, '--write', '--yes', ...(chosenAlias ? ['--model', chosenAlias] : [])]
      await this.config.runCommand('integrate', argv)
    }

    await ui.outro(`${ui.theme.ok('Setup complete.')}  Next: ${ui.theme.accent('byte run "hello from byte"')} · ${ui.theme.accent('byte usage')}`)
    return { status: 'setup_complete', profile, model: chosenAlias }
  }

  private async connectProvider(api: any, flags: any): Promise<string | undefined> {
    const providerId = await ui.select<string>({
      message: 'Which provider?',
      options: PROVIDER_PRESETS.map((p) => ({ value: p.id, label: p.label, hint: p.advanced ? 'advanced' : undefined })),
    })
    const preset = findPreset(providerId)!
    let baseUrl = preset.base_url
    if (preset.custom || !baseUrl) {
      baseUrl = await ui.text({
        message: 'Provider base URL',
        placeholder: 'https://api.example.com/v1',
        validate: (v) => (v.startsWith('http') ? undefined : 'Must be a URL'),
      })
    }
    if (preset.advanced && preset.note) await ui.log.warn(preset.note)
    const key = await ui.password({ message: `${preset.label} API key`, validate: (v) => (v.trim() ? undefined : 'Required') })

    const spin = await ui.spinner()
    spin.start(`Connecting ${preset.label}…`)
    try {
      const res: any = await api.providersAdd({ api_key: key, gateway_mode: flags.mode || preset.gateway_mode, base_url: baseUrl, auto_fetch: true })
      const models: any[] = res.fetch_result?.models ?? res.models ?? []
      spin.stop(`Connected ${preset.label} — ${models.length} model(s) imported.`)
      if (models.length) {
        return ui.select<string>({
          message: 'Default model',
          options: models.slice(0, 50).map((m: any) => ({ value: m.byte_alias, label: m.byte_alias, hint: m.model_id })),
        })
      }
    } catch (err: any) {
      spin.stop('Provider connection failed.')
      await ui.log.error(err?.message ?? String(err))
    }
    return undefined
  }

  private async runNonInteractive(flags: any, profile: string, base: string): Promise<unknown> {
    this.requireToken(flags)
    const api = this.api(flags)
    let imported = 0
    let chosenAlias: string | undefined
    const key = flags['provider-key']
    if (key && !flags['skip-provider']) {
      const preset = flags.provider ? findPreset(flags.provider) : undefined
      const baseUrl = flags['provider-base-url'] || preset?.base_url
      const mode = flags.mode || preset?.gateway_mode || 'byte_compatible'
      if (!baseUrl) {
        return this.error('Provide --provider <preset> or --provider-base-url for the upstream provider.', { exit: 2 })
      }
      const res: any = await api.providersAdd({ api_key: key, gateway_mode: mode, base_url: baseUrl, auto_fetch: true })
      imported = res.fetch_result?.imported ?? res.imported ?? 0
      chosenAlias = res.fetch_result?.models?.[0]?.byte_alias
    }
    await api.optPatch({ default_mode: flags.preset }).catch(() => undefined)
    const keyRes: any = await api.keysCreate({ name: flags['key-name'] || 'cli', preset: flags.preset })
    setByteKey(profile, keyRes.key)
    if (flags.connect) {
      await this.config.runCommand('integrate', [flags.connect, '--write', '--yes', ...(chosenAlias ? ['--model', chosenAlias] : [])])
    }
    if (!this.jsonEnabled()) {
      this.log(`Byte key: ${keyRes.key}`)
      this.log(`Provider models imported: ${imported}`)
    }
    return { byte_key: keyRes.key, provider_models_imported: imported, preset: flags.preset, model: chosenAlias }
  }
}
