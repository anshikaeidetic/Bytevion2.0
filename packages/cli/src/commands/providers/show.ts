import { Args } from '@oclif/core'

import { BaseCommand } from '../../base'
import { renderTable } from '../../lib/output'
import { classifyModel } from '../../lib/providers'

// Derive a human pricing-status from a model row. Prefer an explicit pricing_status the
// backend sets; otherwise infer from whether per-million prices are present (cost/savings
// compare needs them). Unknown → "unpriced" so a custom-provider model that needs
// `providers set-pricing` is obvious at a glance.
export function pricingStatus(m: any): string {
  const explicit = String(m?.pricing_status ?? '').toLowerCase()
  if (explicit) return explicit
  const inP = m?.input_price_per_million ?? m?.input_price ?? null
  const outP = m?.output_price_per_million ?? m?.output_price ?? null
  const has = (v: unknown): boolean => v !== null && v !== undefined && Number.isFinite(Number(v)) && Number(v) > 0
  return has(inP) && has(outP) ? 'priced' : 'unpriced'
}

// The chat-capability label for the table: a chat model is "chat", everything else names its
// modality (image/embedding/realtime/…) so a model that can't serve a coding tool is obvious.
export function chatCapability(m: any): string {
  const modality = classifyModel(m)
  return modality === 'chat' ? 'chat' : modality
}

export default class ProvidersShow extends BaseCommand {
  static description = 'Show one provider connection and the models it imported (alias → upstream model).'

  static examples = ['<%= config.bin %> providers show 12']

  static args = {
    id: Args.integer({ description: 'Connection id (see `bytevion providers list`)', required: true }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(ProvidersShow)
    await this.requireToken(flags)
    const api = this.api(flags)

    const connRes: any = await api.providersList()
    const conns: any[] = connRes.connections ?? (Array.isArray(connRes) ? connRes : [])
    const connection = conns.find((c) => c.id === args.id)
    if (!connection) {
      return this.error(`No provider connection with id ${args.id}. See \`bytevion providers list\`.`, { exit: 2 })
    }

    const modelsRes: any = await api.modelsList()
    const allModels: any[] = Array.isArray(modelsRes) ? modelsRes : modelsRes?.models ?? []
    const models = allModels.filter((m) => m.connection_id === args.id)

    if (this.jsonEnabled()) return { connection, models }

    this.log(`Connection ${connection.id}: ${connection.label ?? '-'}`)
    this.log(`  Base URL:     ${connection.base_url ?? '-'}`)
    this.log(`  Gateway mode: ${connection.gateway_mode ?? '-'}`)
    this.log(`  Status:       ${connection.status ?? '-'}`)
    this.log('')
    if (!models.length) {
      this.log('No models imported for this connection yet. Run `bytevion providers test` or re-add with a working key.')
      return { connection, models }
    }
    // 1.pdf #7: surface Chat-capability (so a non-chat model wired as a coding default is
    // obvious) and Pricing-status (so an unpriced custom model needing `set-pricing` stands out).
    this.log(
      renderTable(
        ['Alias', 'Model', 'Enabled', 'Chat', 'Pricing'],
        models.map((m) => [m.byte_alias ?? '-', m.model_id ?? '-', m.enabled ? 'yes' : 'no', chatCapability(m), pricingStatus(m)]),
      ),
    )
    return { connection, models }
  }
}
