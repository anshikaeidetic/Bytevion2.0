import { Flags } from '@oclif/core'
import { randomUUID } from 'node:crypto'

import { BaseCommand } from '../../base'
import { modelWiringWarnings } from '../integrate'
import { ByteError } from '../../lib/errors'
import {
  PROVIDER_PRESETS,
  type ProviderConnectRequest,
  connectProviderRequest,
  findPreset,
  interpretProviderAddResponse,
  isChatModel,
  isLocalPreset,
  modelPickOptions,
} from '../../lib/providers'
import { interactive } from '../../lib/tty'
import * as ui from '../../lib/ui'

// Validate a provider base URL before we POST it (BV-031). The non-interactive path used to send
// whatever string was passed (or a preset default) with no client-side check, so a typo'd /
// scheme-less URL only failed deep in the gateway. We require a parseable http/https URL here.
// Returns the (unchanged) URL on success; throws a usage error otherwise. Exported for tests.
export function validateProviderBaseUrl(url: string): string {
  let parsed: URL
  try {
    parsed = new URL(url)
  } catch {
    throw new ByteError(
      `Invalid provider base URL "${url}". It must be a full http(s) URL, e.g. https://api.example.com/v1.`,
      'BYTE_PROVIDER_URL_INVALID',
      2,
    )
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new ByteError(
      `Provider base URL "${url}" must use http:// or https:// (got "${parsed.protocol}").`,
      'BYTE_PROVIDER_URL_INVALID',
      2,
    )
  }
  return url
}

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
    await this.requireToken(flags)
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
    // BV-031: validate the base URL is a real http(s) URL before sending it. The interactive
    // text prompt already enforced startsWith('http'); this catches the non-interactive path
    // (a flag/preset value) so a scheme-less or malformed URL fails fast as a usage error.
    baseUrl = validateProviderBaseUrl(baseUrl)

    // The one canonical connect request (upsert lives in connectProviderRequest: re-running
    // `providers add` updates the matching connection in place instead of creating a duplicate;
    // the --upsert flag stays as a documented affirmation of that default). Local runtimes need
    // no upstream key; an empty string makes the backend store a keyless connection rather than
    // rejecting a missing field.
    const req: ProviderConnectRequest = {
      apiKey: apiKey ?? '',
      gatewayMode: mode,
      baseUrl,
      label: flags.label,
      autoFetch: !flags['no-fetch'],
    }
    const idempotencyKey = flags['idempotency-key'] || randomUUID()

    if (interactive() && !this.jsonEnabled()) {
      const spin = await ui.spinner()
      spin.start('Connecting provider…')
      let res: any
      try {
        res = await connectProviderRequest(api, req, idempotencyKey)
      } catch (err) {
        spin.stop('Connection failed.')
        throw err
      }
      const { models } = interpretProviderAddResponse(res)
      spin.stop(`Connected. ${models.length} model(s) imported.`)
      if (models.length) {
        // BYTE-1: chat models first, each tagged with its modality; no slice cap (clack
        // windows via maxItems and searches as you type), so a chat model past index 50 is
        // still selectable. value stays the byte alias.
        const options = modelPickOptions(models)
        const alias = await ui.select<string>({
          message: 'Model id to use in your tools',
          options: options.map(({ value, label, hint }) => ({ value, label, hint })),
          maxItems: 12,
        })
        const picked = models.find((m: any) => m.byte_alias === alias)
        // P: a non-chat pick can't serve a coding tool's completions; confirm before enabling.
        if (picked && !isChatModel(picked)) {
          const proceed = await ui.confirm({
            message: `${alias} is not a chat model and will not serve chat completions. Use it anyway?`,
            initialValue: false,
          })
          if (!proceed) return res
        }
        // P: surface the BYTE-2/3 quirk-family advisories for the chosen alias.
        for (const w of modelWiringWarnings(alias)) await ui.log.warn(w)
        // Enable the chosen model so the gateway can serve it immediately.
        if (picked?.id) await api.modelEnable(picked.id).catch(() => undefined)
        await ui.note(`${alias}\n\n${ui.theme.muted('Enabled and ready. Use this id in your tools.')}`, 'Model id')
      }
      return res
    }

    const res: any = await connectProviderRequest(api, req, idempotencyKey)
    const out = interpretProviderAddResponse(res)
    // Enable the first CHAT model so the gateway is usable right away — an embeddings/image-first
    // catalog must not auto-wire a non-chat default (matches the interactive path's isChatModel pick).
    const firstModel = out.models.find((m: any) => isChatModel(m)) ?? out.models[0]
    if (firstModel?.id) await api.modelEnable(firstModel.id).catch(() => undefined)
    if (this.jsonEnabled()) return res
    this.log(`Provider connection added (id ${out.connId}). Models imported: ${out.imported}.${firstModel?.byte_alias ? ` Enabled ${firstModel.byte_alias}.` : ''}`)
    // P: warn on the auto-enabled model's quirk families (BYTE-2/3) so the user knows a large
    // max_tokens / reasoning_effort=minimal will be reshaped by the gateway. Non-json only.
    if (firstModel?.byte_alias) for (const w of modelWiringWarnings(firstModel.byte_alias)) this.warn(w)
    return res
  }
}
