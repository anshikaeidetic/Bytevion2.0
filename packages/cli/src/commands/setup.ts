import { Flags } from '@oclif/core'

import { BaseCommand } from '../base'
import { deviceLogin } from '../lib/auth'
import { getByteKey, getProfileByteKey, getToken, setByteKey } from '../lib/credentials'
import { detectTools } from '../lib/detect'
import { findIntegration } from '../lib/integrations'
import { ByteError } from '../lib/errors'
import { maskKey } from '../lib/output'
import { PRESET_CARDS } from '../lib/presets'
import {
  PROVIDER_PRESETS,
  connectProviderRequest,
  findPreset,
  interpretProviderAddResponse,
  isChatModel,
  modelPickOptions,
} from '../lib/providers'
import { interactive } from '../lib/tty'
import type { WizardPorts } from '../lib/tui'
import * as ui from '../lib/ui'

type ProviderResult = { alias?: string; status: 'connected' | 'saved' | 'skipped' | 'failed' }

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
      description: 'Optimization mode',
      options: ['maximum', 'balanced', 'max_savings', 'lowest_latency', 'reliability_first'],
      default: 'maximum',
    }),
    'key-name': Flags.string({ description: 'Name for the Byte key', default: 'cli' }),
    'skip-provider': Flags.boolean({ description: 'Skip connecting a provider' }),
    connect: Flags.string({ description: 'Tool to wire after setup (e.g. opencode, codex)' }),
    'show-secret': Flags.boolean({
      description: 'Print the full Byte key in --json output (default: redacted to a prefix). The key is still saved to your profile.',
      default: false,
    }),
  }

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Setup)
    const profile = this.profileFrom(flags)
    const base = this.baseUrlFrom(flags)

    if (this.jsonEnabled() || !interactive()) {
      return this.runNonInteractive(flags, profile, base)
    }

    // Full-screen Ink wizard when the terminal supports it. Any failure inside the island
    // returns {status:'fallback'} and we drop through to the clack flow below — no regression.
    const tui = require('../lib/tui')
    if (tui.useInk({ json: this.jsonEnabled() })) {
      const ports = this.buildWizardPorts(flags, profile, base)
      const res = await tui.renderWizardIsland({
        plainColor: Boolean(process.env.NO_COLOR),
        ascii: tui.computeAscii(),
        version: this.config.version,
        initial: { signedIn: Boolean(getToken(profile)), email: undefined, byteKey: getByteKey(profile) },
        ports,
        providerPresets: PROVIDER_PRESETS,
        presetCards: PRESET_CARDS,
      })
      if (res.status === 'cancelled') return this.exit(130)
      if (res.status === 'done') {
        if (res.summary.connect) {
          await this.config.runCommand('integrate', [
            res.summary.connect,
            '--write',
            '--yes',
            ...(res.summary.model ? ['--model', res.summary.model] : []),
          ])
        }
        return res.summary
      }
      // status === 'fallback' → continue to the clack flow.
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
    let provider: ProviderResult = { status: 'skipped' }
    if (!flags['skip-provider']) {
      const existing: any = await api.providersList().catch(() => ({ connections: [] }))
      const conns: any[] = existing.connections ?? (Array.isArray(existing) ? existing : [])
      let addNew = true
      if (conns.length) {
        addNew =
          (await ui.select<string>({
            message: 'Provider',
            options: [
              { value: 'existing', label: `Use existing connection (${conns.length})` },
              { value: 'new', label: 'Connect a new provider' },
            ],
          })) === 'new'
        if (!addNew) provider = { status: 'connected' }
      }
      if (addNew) {
        provider = await this.connectProvider(api, flags)
      }
    }

    // 3) Choose the optimization mode
    const preset = await ui.select<string>({
      message: 'Optimization mode',
      options: PRESET_CARDS.map((c) => ({ value: c.value, label: c.label, hint: c.hint })),
      initialValue: PRESET_CARDS.some((c) => c.value === flags.preset) ? flags.preset : 'maximum',
    })

    // 4) Create a Byte key — a stored or env key only counts after it VERIFIES against the
    // gateway (a stale env export from before a rotation/reset must trigger a fresh mint,
    // not a checkmark over a dead credential).
    let byteKey: string | undefined = getProfileByteKey(profile) ?? getByteKey(profile)
    if (byteKey && !(await this.keyVerifies(api, byteKey))) {
      await ui.log.warn('Your stored Byte key no longer verifies (rotated or reset server-side); minting a fresh one.')
      byteKey = undefined
    }
    if (!byteKey) {
      const name = await ui.text({ message: 'Name this Byte key', defaultValue: flags['key-name'] || 'cli' })
      const res: any = await api.keysCreate({ name: name || 'cli', preset })
      byteKey = String(res.key)
      setByteKey(profile, byteKey)
      if (!(await this.keyVerifies(api, byteKey))) {
        throw new ByteError('The freshly minted key did not verify against the gateway. Run `bytevion doctor`.', 'BYTE_KEY_VERIFY_FAILED', 4)
      }
      await ui.revealSecret('Your Byte API key', byteKey)
    }

    // 5) Apply the optimization mode to the org
    await this.warnStep('Could not apply the optimization mode', () => api.optPatch({ default_mode: preset }))
    await ui.log.success(`Optimizations: ${preset} mode applied — every layer this mode enables now runs on each request.`)

    // 6) Connect a tool — installed harnesses (lib/detect) float to the top, marked and
    // pre-selected, so the common path is a single enter. Auto-writable detections lead.
    const detected = detectTools().filter((d) => d.installed)
    const detectedKeys = new Set(detected.map((d) => d.key))
    const curated = ['opencode', 'claude-code', 'codex', 'crush', 'droid', 'cursor', 'cline', 'aider']
    const options = [
      ...detected.filter((d) => d.canAutoWrite).slice(0, 6).map((d) => ({ value: d.key, label: `${d.title} (detected)` })),
      ...detected.filter((d) => !d.canAutoWrite).slice(0, 3).map((d) => ({ value: d.key, label: `${d.title} (detected, manual steps)` })),
      ...curated.filter((key) => !detectedKeys.has(key)).map((key) => ({ value: key, label: findIntegration(key)?.title ?? key })),
      { value: 'skip', label: 'Skip for now' },
    ]
    const connect = await ui.searchSelect<string>({
      message: 'Connect a coding tool now? (type to filter)',
      options,
      initialValue: options[0]?.value,
    })
    if (connect !== 'skip') {
      const argv = [connect, '--write', '--yes', ...(provider.alias ? ['--model', provider.alias] : [])]
      await this.config.runCommand('integrate', argv)
    }

    // Accurate close-out — never claim a provider is wired when it is not.
    const tips: string[] = [`${ui.theme.accent('bytevion run "hello from byte"')}`, `${ui.theme.accent('bytevion usage')}`]
    if (provider.status === 'saved') {
      await ui.note(
        `Your provider is saved but no model loaded yet. Fix the key/URL, then run ${ui.theme.accent('bytevion providers test')}.`,
        'One thing left',
      )
    } else if (provider.status === 'skipped' && !flags['skip-provider']) {
      tips.unshift(`${ui.theme.accent('bytevion providers add')}`)
    }
    await ui.outro(`${ui.theme.ok('Setup complete.')}  Next: ${tips.join(' · ')}`)
    return { status: 'setup_complete', profile, model: provider.alias, provider: provider.status, preset }
  }

  // Run a best-effort setup step that should not abort the wizard, but whose failure the
  // user still deserves to see. Replaces silent `.catch(() => undefined)` swallowing: on
  // failure we fold the upstream "CODE: reason" into a single warning and carry on.
  private async keyVerifies(api: ReturnType<BaseCommand['api']>, byteKey: string): Promise<boolean> {
    try {
      await api.models(byteKey)
      return true
    } catch {
      return false
    }
  }

  private async warnStep(label: string, fn: () => Promise<unknown>): Promise<void> {
    try {
      await fn()
    } catch (err) {
      const detail = err instanceof ByteError ? `${err.code}: ${err.message}` : err instanceof Error ? err.message : String(err)
      if (!this.jsonEnabled()) await ui.log.warn(`${label}: ${detail}`)
    }
  }

  // Adapts the existing auth + API surface into the WizardPorts the Ink island calls. Every port
  // wraps a call the clack flow already uses, so both paths hit identical backend behavior.
  private buildWizardPorts(flags: any, profile: string, base: string): WizardPorts {
    const api = this.api(flags)
    return {
      signIn: async () => {
        const r = await deviceLogin({ baseUrl: base, profile })
        return { email: r.email }
      },
      listProviders: async () => {
        const existing: any = await api.providersList().catch(() => ({ connections: [] }))
        return existing.connections ?? (Array.isArray(existing) ? existing : [])
      },
      connectProvider: async (a) => {
        const res: any = await connectProviderRequest(api, {
          apiKey: a.apiKey,
          gatewayMode: flags.mode || a.mode,
          baseUrl: a.baseUrl,
        })
        const out = interpretProviderAddResponse(res)
        const status: 'connected' | 'saved' | 'failed' = out.failed && !out.models.length ? 'saved' : 'connected'
        return {
          status,
          models: out.models,
          connId: out.connId,
          error: out.failed ? out.errorMessage ?? 'Provider models could not be loaded.' : undefined,
        }
      },
      rotateAndTest: async (connId, apiKey) => {
        try {
          await api.providersRotate(connId, apiKey)
          const test: any = await api.providersTest(connId)
          const models: any[] = test.models ?? []
          return { models, error: models.length ? undefined : 'No models returned.' }
        } catch (err: any) {
          return { models: [], error: err?.message ?? String(err) }
        }
      },
      // The Ink island wraps these best-effort steps in its own try/catch (it cannot print
      // a warning over the full-screen render), so the ports surface errors by throwing
      // rather than swallowing them here.
      enableModel: async (id) => {
        await api.modelEnable(id)
      },
      createByteKey: async (name, preset) => {
        const res: any = await api.keysCreate({ name: name || 'cli', preset })
        const key = String(res.key)
        setByteKey(profile, key)
        return { key }
      },
      applyPreset: async (preset) => {
        await api.optPatch({ default_mode: preset })
      },
    }
  }

  private async connectProvider(api: any, flags: any): Promise<ProviderResult> {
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
    let out: ReturnType<typeof interpretProviderAddResponse>
    try {
      const res: any = await connectProviderRequest(api, { apiKey: key, gatewayMode: flags.mode || preset.gateway_mode, baseUrl })
      out = interpretProviderAddResponse(res)
    } catch (err: any) {
      spin.stop('Could not save the provider connection.')
      await ui.log.error(err?.message ?? String(err))
      return { status: 'failed' }
    }
    const connId = out.connId
    let models: any[] = out.models

    // Retry / keep / skip loop — a failed model import never silently passes as success.
    for (;;) {
      if (!out.failed || models.length) {
        spin.stop(`Connected ${preset.label} — ${models.length} model(s) imported.`)
        break
      }
      spin.stop(`Saved ${preset.label}, but its models could not be loaded.`)
      await ui.log.warn(out.errorMessage ?? 'The provider URL or key looks unreachable right now.')
      const choice = await ui.select<string>({
        message: 'What would you like to do?',
        options: [
          { value: 'retry', label: 'Re-enter the key and retry' },
          { value: 'keep', label: 'Keep it — I will pick a model later' },
          { value: 'skip', label: 'Skip the provider for now' },
        ],
      })
      if (choice !== 'retry' || !connId) return { status: choice === 'skip' ? 'skipped' : 'saved' }
      const retryKey = await ui.password({ message: `${preset.label} API key`, validate: (v) => (v.trim() ? undefined : 'Required') })
      spin.start('Retrying…')
      try {
        await api.providersRotate(connId, retryKey)
        const test: any = await api.providersTest(connId)
        models = test.models ?? []
        out = { ...out, failed: !models.length, errorMessage: models.length ? undefined : 'No models returned.' }
      } catch (err: any) {
        models = []
        // Empty-message errors fall through to the generic warn line above, matching the
        // old `last_error || fetch_error || fallback` chaining.
        out = { ...out, failed: true, errorMessage: (err?.message ?? String(err)) || undefined }
      }
    }

    if (models.length) {
      // Chat models first; non-chat models (image/realtime/video/search/embedding) are
      // tagged so a coding-tool default is never silently wired to a model that can't chat.
      // No slice cap (BYTE-1): clack windows the list via maxItems and searches as you type,
      // so a chat model past index 50 stays selectable.
      const options = modelPickOptions(models)
      const alias = await ui.select<string>({ message: 'Default model', options: options.map(({ value, label, hint }) => ({ value, label, hint })), maxItems: 12 })
      const picked = models.find((m: any) => m.byte_alias === alias)
      // If a non-chat model was chosen, confirm before wiring it — it would not serve the
      // chat/completions a coding tool sends.
      if (picked && !isChatModel(picked)) {
        const proceed = await ui.confirm({
          message: `${alias} is not a chat model and will not work as a coding-tool default. Use it anyway?`,
          initialValue: false,
        })
        if (!proceed) return { status: 'saved' }
      }
      // Enable the chosen model so the gateway can route to it right away. Imported models
      // start disabled; without this the first `bytevion run` would hit BYTE_ALIAS_NOT_CONFIGURED.
      if (picked?.id) await this.warnStep('Could not enable the selected model', () => api.modelEnable(picked.id))
      return { alias, status: 'connected' }
    }
    return { status: 'saved' }
  }

  private async runNonInteractive(flags: any, profile: string, base: string): Promise<unknown> {
    await this.requireToken(flags)
    const api = this.api(flags)
    let imported = 0
    let providerStatus: ProviderResult['status'] = flags['skip-provider'] ? 'skipped' : 'skipped'
    let providerError: string | undefined
    let chosenAlias: string | undefined
    const key = flags['provider-key']
    // A named provider with no key is a usage mistake in non-interactive mode: there is no
    // prompt to fill it, so connecting silently no-ops today. Make that explicit.
    if (flags.provider && !key && !flags['skip-provider']) {
      return this.error('--provider needs --provider-key (or set BYTE_PROVIDER_KEY) in non-interactive mode.', { exit: 2 })
    }
    if (key && !flags['skip-provider']) {
      const preset = flags.provider ? findPreset(flags.provider) : undefined
      const baseUrl = flags['provider-base-url'] || preset?.base_url
      const mode = flags.mode || preset?.gateway_mode || 'byte_compatible'
      if (!baseUrl) {
        return this.error('Provide --provider <preset> or --provider-base-url for the upstream provider.', { exit: 2 })
      }
      const res: any = await connectProviderRequest(api, { apiKey: key, gatewayMode: mode, baseUrl })
      const out = interpretProviderAddResponse(res)
      imported = out.imported
      // Prefer the first CHAT model as the auto-wired default so a non-interactive setup never
      // silently lands on an image/embedding/realtime endpoint; fall back to the first model.
      const firstModel = out.models.find((m: any) => isChatModel(m)) ?? out.models[0]
      chosenAlias = firstModel?.byte_alias
      // Enable the first model so the gateway works immediately (imported models start disabled).
      if (firstModel?.id) await this.warnStep('Could not enable the imported model', () => api.modelEnable(firstModel.id))
      if (out.failed) {
        providerStatus = 'saved'
        providerError = out.errorMessage
      } else {
        providerStatus = 'connected'
      }
    }
    await this.warnStep('Could not apply the optimization mode', () => api.optPatch({ default_mode: flags.preset }))
    const keyRes: any = await api.keysCreate({ name: flags['key-name'] || 'cli', preset: flags.preset })
    setByteKey(profile, keyRes.key)
    if (flags.connect) {
      const argv = [flags.connect, '--write', '--yes', ...(chosenAlias ? ['--model', chosenAlias] : [])]
      await this.config.runCommand('integrate', argv)
    }
    if (!this.jsonEnabled()) {
      this.log(`Byte key: ${keyRes.key}`)
      this.log(`Provider models imported: ${imported}`)
      if (providerStatus === 'saved') this.log(`Provider saved but models not loaded: ${providerError ?? 'unreachable'}. Run \`bytevion providers test\`.`)
    }
    // L (setup half): the key is always persisted to the profile, but --json redacts it to a
    // prefix by default so it does not leak into CI logs / process output. --show-secret opts
    // back into the full value for the one-shot capture flows that need it.
    const showSecret = Boolean(flags['show-secret'])
    return {
      byte_key: showSecret ? keyRes.key : maskKey(keyRes.key),
      byte_key_redacted: !showSecret,
      provider_models_imported: imported,
      provider: providerStatus,
      provider_error: providerError,
      preset: flags.preset,
      model: chosenAlias,
    }
  }
}
