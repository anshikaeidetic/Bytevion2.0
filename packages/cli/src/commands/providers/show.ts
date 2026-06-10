import { Args } from '@oclif/core'

import { BaseCommand } from '../../base'
import { resolveActiveKeyContext, resolveActiveKeyState } from '../../lib/api'
import { keySuffix } from '../../lib/config'
import { getByteKeyPrefix } from '../../lib/credentials'
import { renderTable } from '../../lib/output'
import { classifyModel } from '../../lib/providers'

// The live state of the profile's active Byte key, as resolveActiveKeyState reports it. A key
// is org-scoped (it carries an optimization profile, never a model allowlist), so this plus a
// model's org-level enabled flag is all that decides whether the model is servable under the key.
interface KeyState {
  configured: boolean
  active: boolean
}

// Map (model org-enabled?, active-key state) to the "In primary" cell, kept pure so it tests
// without HTTP. "-" when no key is configured for the profile at all (nothing to serve under);
// otherwise "yes" only when the model is org-enabled AND the active key is live, else "no" (the
// model is disabled, or the key is revoked/expired/absent so it cannot serve anything today).
export function inPrimaryCell(enabled: boolean, key: KeyState): string {
  if (!key.configured) return '-'
  return enabled && key.active ? 'yes' : 'no'
}

// The machine form of the same answer for --json: null when no key is configured (mirrors the
// "-" cell), otherwise the boolean the "yes"/"no" cell renders.
export function inPrimaryFlag(enabled: boolean, key: KeyState): boolean | null {
  if (!key.configured) return null
  return Boolean(enabled && key.active)
}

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
  static description =
    'Show one provider connection and the models it imported (alias → upstream model). A Byte key serves every ' +
    'model enabled for your org (keys carry an optimization profile, not a model allowlist). The In primary column ' +
    "shows whether each model is usable under the profile's active key right now."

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

    // Resolve whether the profile's active key is live, so each model row can report whether it
    // is servable under that key right now. Best-effort (never throws): on an outage the key
    // reads not-active so the column degrades to "no"/"-" rather than failing the command.
    const profile = this.profileFrom(flags)
    const keyState = await resolveActiveKeyState(api, profile)
    const primaryKey = {
      prefix_last4: keySuffix(getByteKeyPrefix(profile)) ?? null,
      preset: null as string | null,
      active: keyState.active,
    }
    // The active key's bound preset comes from the same control-plane resolution config/whoami
    // use; only fetch it when a key is actually configured (no key -> nothing to label).
    if (keyState.configured) {
      const ctx = await resolveActiveKeyContext(api, profile)
      primaryKey.preset = ctx.preset ?? null
    }

    if (this.jsonEnabled()) {
      // Superset of the original payload: each model gains in_primary (boolean, or null when no
      // key is configured) and a top-level primary_key, so machine consumers see the same answer
      // the table shows without re-deriving it. Existing fields are untouched.
      return {
        connection,
        models: models.map((m) => ({ ...m, in_primary: inPrimaryFlag(Boolean(m.enabled), keyState) })),
        primary_key: primaryKey,
      }
    }

    this.log(`Connection ${connection.id}: ${connection.label ?? '-'}`)
    this.log(`  Base URL:     ${connection.base_url ?? '-'}`)
    this.log(`  Gateway mode: ${connection.gateway_mode ?? '-'}`)
    this.log(`  Status:       ${connection.status ?? '-'}`)
    // A Byte key is org-scoped: whichever key is active serves every model enabled for the org,
    // so surface which key is active (and its preset) here, then let the In primary column show
    // per-model whether that key can serve each one right now.
    this.log(
      `  Primary key:  ${
        primaryKey.prefix_last4 ? `…${primaryKey.prefix_last4} (preset ${primaryKey.preset ?? '-'})` : 'none'
      }`,
    )
    this.log('')
    if (!models.length) {
      this.log('No models imported for this connection yet. Run `bytevion providers test` or re-add with a working key.')
      return { connection, models, primary_key: primaryKey }
    }
    // 1.pdf #7: surface Chat-capability (so a non-chat model wired as a coding default is
    // obvious) and Pricing-status (so an unpriced custom model needing `set-pricing` stands out).
    // In primary: whether each model is servable under the profile's active key right now (keys
    // are org-scoped, so this is org-enabled AND the active key being live, never a per-key list).
    this.log(
      renderTable(
        ['Alias', 'Model', 'Enabled', 'Chat', 'Pricing', 'In primary'],
        models.map((m) => [
          m.byte_alias ?? '-',
          m.model_id ?? '-',
          m.enabled ? 'yes' : 'no',
          chatCapability(m),
          pricingStatus(m),
          inPrimaryCell(Boolean(m.enabled), keyState),
        ]),
      ),
    )
    return { connection, models, primary_key: primaryKey }
  }
}
