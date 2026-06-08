import { Flags } from '@oclif/core'
import { randomUUID } from 'node:crypto'

import { BaseCommand } from '../../base'
import { PROVIDER_PRESETS, findPreset, isLocalPreset } from '../../lib/providers'
import { interactive } from '../../lib/tty'
import * as ui from '../../lib/ui'

export default class ProvidersAdd extends BaseCommand {
  static description = 'Connect an upstream provider key (BYOK). Byte stores it encrypted and imports models.'

  static examples = [
    '<%= config.bin %> providers add --provider deepseek --api-key sk-...',
    '<%= config.bin %> providers add --provider ollama   # local runtime, no key',
    '<%= config.bin %> providers add --provider deepseek --api-key sk-... --upsert',
    '<%= config.bin %> providers add --provider custom --provider-base-url https://api.example.com/v1 --api-key ...',
  ]

  static flags = {
    provider: Flags.string({ description: 'Provider preset id (openai, deepseek, anthropic, …)' }),
    'api-key': Flags.string({ description: 'Upstream provider API key', env: 'BYTE_PROVIDER_KEY' }),
    'provider-base-url': Flags.string({ description: 'Custom base URL (for --provider custom or to override)' }),
    mode: Flags.string({ description: 'Gateway mode (byte_compatible/byte_messages/byte_generative/byte_embeddings)' }),
    label: Flags.string({ description: 'Label for this connection' }),
    'no-fetch': Flags.boolean({ description: 'Skip auto-importing the model list' }),
    upsert: Flags.boolean({ description: 'Update the matching connection in place instead of creating a duplicate (now the default; flag kept for clarity)' }),
    'idempotency-key': Flags.string({
      description: 'Idempotency key so a retried add does not create a duplicate connection (auto-generated if omitted)',
    }),
  }

  async run(): Promise<unknown> {
    const { flags } = await this.parse(ProvidersAdd)
    this.requireToken(flags)
    const api = this.api(flags)

    let preset = flags.provider ? findPreset(flags.provider) : undefined
    if (flags.provider && !preset) {
      return this.error(`Unknown provider "${flags.provider}". Run \`bytevion providers add --help\` for the list.`, { exit: 2 })
    }
    let baseUrl = flags['provider-base-url'] || preset?.base_url
    let mode = flags.mode || preset?.gateway_mode || 'byte_compatible'
    let apiKey = flags['api-key']
    // Local runtimes (ollama/lmstudio/vllm) authenticate with nothing; never demand a key.
    const localNoKey = preset ? isLocalPreset(preset.id) : false

    if (interactive() && !this.jsonEnabled() && (!preset || !baseUrl || (!apiKey && !localNoKey))) {
      if (!preset) {
        const id = await ui.select<string>({
          message: 'Which provider?',
          options: PROVIDER_PRESETS.map((p) => ({ value: p.id, label: p.label, hint: p.local ? 'local, no key' : p.advanced ? 'advanced' : undefined })),
        })
        preset = findPreset(id)!
        baseUrl = preset.base_url
        mode = preset.gateway_mode
      }
      const isLocal = preset ? isLocalPreset(preset.id) : false
      if (preset.custom || !baseUrl) {
        baseUrl = await ui.text({ message: 'Provider base URL', placeholder: isLocal ? 'http://localhost:11434/v1' : 'https://api.example.com/v1', initialValue: baseUrl, validate: (v) => (v.startsWith('http') ? undefined : 'Must be a URL') })
      }
      if (preset.advanced && preset.note) await ui.log.warn(preset.note)
      if (!apiKey && !isLocal) apiKey = await ui.password({ message: `${preset.label} API key`, validate: (v) => (v.trim() ? undefined : 'Required') })
    }

    if (!apiKey && !localNoKey) return this.error('Missing --api-key (or run interactively).', { exit: 2 })
    if (!baseUrl) return this.error('Missing provider base URL. Pass --provider <preset> or --provider-base-url.', { exit: 2 })

    const body: Record<string, unknown> = { gateway_mode: mode, base_url: baseUrl, auto_fetch: !flags['no-fetch'] }
    // Local runtimes need no upstream key; send an empty string so the backend stores a
    // keyless connection rather than rejecting a missing field.
    body.api_key = apiKey ?? ''
    if (flags.label) body.label = flags.label
    // Idempotent by default: re-running `providers add` updates the matching connection in
    // place instead of creating a duplicate. The --upsert flag stays as a documented
    // affirmation (no-op since this is already the default).
    body.upsert = true
    const idempotencyKey = flags['idempotency-key'] || randomUUID()

    if (interactive() && !this.jsonEnabled()) {
      const spin = await ui.spinner()
      spin.start('Connecting provider…')
      let res: any
      try {
        res = await api.providersAdd(body, idempotencyKey)
      } catch (err) {
        spin.stop('Connection failed.')
        throw err
      }
      const models: any[] = res.fetch_result?.models ?? res.models ?? []
      spin.stop(`Connected. ${models.length} model(s) imported.`)
      if (models.length) {
        const alias = await ui.select<string>({
          message: 'Model id to use in your tools',
          options: models.slice(0, 50).map((m: any) => ({ value: m.byte_alias, label: m.byte_alias, hint: m.model_id })),
        })
        // Enable the chosen model so the gateway can serve it immediately.
        const picked = models.find((m: any) => m.byte_alias === alias)
        if (picked?.id) await api.modelEnable(picked.id).catch(() => undefined)
        await ui.note(`${alias}\n\n${ui.theme.muted('Enabled and ready. Use this id in your tools.')}`, 'Model id')
      }
      return res
    }

    const res: any = await api.providersAdd(body, idempotencyKey)
    // Enable the first imported model so the gateway is usable right away.
    const firstModel = (res.fetch_result?.models ?? res.models ?? [])[0]
    if (firstModel?.id) await api.modelEnable(firstModel.id).catch(() => undefined)
    if (this.jsonEnabled()) return res
    const id = res.id ?? res.connection?.id
    const imported = res.fetch_result?.imported ?? res.imported ?? 0
    this.log(`Provider connection added (id ${id}). Models imported: ${imported}.${firstModel?.byte_alias ? ` Enabled ${firstModel.byte_alias}.` : ''}`)
    return res
  }
}
