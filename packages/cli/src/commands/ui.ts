import { BaseCommand } from '../base'
import { fmtNum, fmtUsd, num } from '../lib/output'
import {
  computeAscii,
  renderUiIsland,
  useInk,
  type UiCheck,
  type UiData,
  type UiRequestRow,
  type UiSummary,
} from '../lib/tui'
import { inspectJson, inspectLines } from './inspect'
import { makeInFlightGuard } from './dash'
import { cacheOf } from './requests'

export default class Ui extends BaseCommand {
  static description =
    'Full-screen dashboard: Overview (served/discounted/bill/savings/would-have-paid), live Requests tail with an inspect detail pane, Providers, and Health. Falls back to a static summary on non-TTY/CI.'

  static examples = ['<%= config.bin %> ui']

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Ui)
    await this.requireToken(flags)
    const api = this.api(flags)
    const settle = async <T>(p: Promise<T>): Promise<T | undefined> => {
      try {
        return await p
      } catch {
        return undefined
      }
    }

    const loadSummary = async (): Promise<{ summary: UiSummary; savingsSeries: number[]; gateway: 'healthy' | 'down' | 'unknown' }> => {
      const [summary, usage, health] = await Promise.all([
        settle(api.dashboard()),
        settle(api.usage('day', { limit: 14 })),
        settle(api.health()),
      ])
      const s: any = summary ?? {}
      const buckets: any[] = Array.isArray((usage as any)?.series) ? (usage as any).series : []
      const h: any = health ?? {}
      return {
        summary: {
          requests: num(s.total_requests ?? s.requests),
          served: num(s.served_from_cache),
          discounted: num(s.provider_discounted),
          discountUsd: num(s.provider_cached_discount_usd),
          bill: num(s.cost_byte_usd ?? s.cost_usd),
          savings: num(s.savings_usd ?? s.total_savings_usd),
          wouldHavePaid: num(s.would_have_paid_usd ?? s.cost_raw_usd),
          tokensIn: num(s.tokens_in),
          tokensOut: num(s.tokens_out),
          contextTrimmed: num(s.context_trimmed_tokens),
        },
        savingsSeries: buckets.map((b) => num(b.savings_usd)),
        gateway: h.status === 'ready' || h.status === 'ok' ? 'healthy' : h.status ? 'down' : 'unknown',
      }
    }

    const loadRequests = async (): Promise<UiRequestRow[]> => {
      const res: any = await settle(api.requests({ limit: 20 }))
      const list: any[] = Array.isArray(res?.requests) ? res.requests : Array.isArray(res) ? res : []
      return list.map((r) => ({
        id: String(r.id ?? r.request_id ?? '-'),
        when: String(r.received_at ?? r.created_at ?? '').replace('T', ' ').slice(5, 16),
        model: String(r.model ?? r.routed_model ?? r.selected_alias ?? r.alias ?? '-'),
        status: String(r.status ?? '-'),
        latencyMs: num(r.total_latency_ms ?? r.latency_ms),
        tokens: num(r.tokens_in) + num(r.tokens_out),
        costUsd: num(r.byte_cost_usd ?? r.cost_usd),
        savedUsd: num(r.savings_usd),
        provenance: cacheOf(r),
      }))
    }

    const runChecks = async (): Promise<UiCheck[]> => {
      const checks: UiCheck[] = []
      const health: any = await settle(api.health())
      checks.push({ name: 'gateway reachable', ok: Boolean(health), detail: health?.status ? String(health.status) : 'no response' })
      const summary: any = await settle(api.dashboard())
      checks.push({ name: 'authenticated org', ok: Boolean(summary), detail: summary ? `${num(summary.total_requests)} requests on record` : 'auth failed' })
      const connections: any = await settle(api.providersList())
      const connList: any[] = Array.isArray(connections) ? connections : (connections?.connections ?? [])
      checks.push({ name: 'provider connections', ok: connList.length > 0, detail: `${connList.length} connected` })
      const models: any = await settle(api.modelsList())
      const modelList: any[] = Array.isArray(models) ? models : (models?.models ?? [])
      const enabled = modelList.filter((m: any) => m?.enabled !== false)
      checks.push({ name: 'enabled models', ok: enabled.length > 0, detail: `${enabled.length} enabled` })
      return checks
    }

    const loadProviders = async (): Promise<UiData['providers']> => {
      const connections: any = await settle(api.providersList())
      const list: any[] = Array.isArray(connections) ? connections : (connections?.connections ?? [])
      return list.map((c) => ({
        label: String(c.label ?? c.gateway_label ?? '-'),
        mode: String(c.gateway_mode ?? c.adapter_profile ?? '-'),
        models: num(c.models_fetched ?? (Array.isArray(c.models) ? c.models.length : 0)),
        status: String(c.status ?? (c.fetch_result?.status === 'ok' ? 'ready' : c.fetch_result?.status ?? '-')),
      }))
    }

    const guardedSummary = makeInFlightGuard(loadSummary)
    const guardedRequests = makeInFlightGuard(loadRequests)

    const [first, requests, providers] = await Promise.all([
      guardedSummary().catch(() => ({ summary: emptySummary(), savingsSeries: [], gateway: 'unknown' as const })),
      loadRequests().catch(() => []),
      loadProviders().catch(() => []),
    ])
    const profile: any = await settle(api.me())
    const data: UiData = {
      email: profile?.email,
      org: profile?.org_name ?? profile?.org,
      gateway: first.gateway,
      summary: first.summary,
      savingsSeries: first.savingsSeries,
      requests,
      providers,
      checks: [],
    }

    if (useInk({ json: this.jsonEnabled() })) {
      const res = await renderUiIsland({
        data,
        ports: {
          refreshSummary: () => guardedSummary(),
          refreshRequests: () => guardedRequests(),
          detailLines: async (id: string) => {
            const detail: any = await api.requestDetail(id)
            const trace: any = await api.decisionTrace(id).catch(() => ({}))
            return inspectLines(inspectJson(detail, trace))
          },
          runChecks,
        },
        ascii: computeAscii(),
        plainColor: Boolean(process.env.NO_COLOR),
        version: this.config.version,
      })
      if (res.status !== 'fallback') return data
    }

    // Static fallback (non-TTY / CI / narrow terminal / opt-out): a compact one-shot
    // summary with exit 0 - the contract is "always usable, never hangs".
    if (this.jsonEnabled()) return data
    const s = data.summary
    this.log(`Gateway ${data.gateway} · ${data.email ?? ''}${data.org ? ` (${data.org})` : ''}`)
    this.log(
      `Requests ${fmtNum(s.requests)} · served ${fmtNum(s.served)} · discounted ${fmtNum(s.discounted)} · bill ${fmtUsd(s.bill)} · saved ${fmtUsd(s.savings)} · would-have-paid ${fmtUsd(s.wouldHavePaid)}`,
    )
    this.log(`Provider discounts ${fmtUsd(s.discountUsd)} (not Byte savings) · context trimmed ${fmtNum(s.contextTrimmed)} tok`)
    for (const row of data.requests.slice(0, 8)) {
      this.log(`  ${row.id.padStart(6)} ${row.model.padEnd(20).slice(0, 20)} ${row.status.padEnd(8)} ${String(row.latencyMs).padStart(6)}ms ${fmtUsd(row.costUsd)} ${row.provenance}`)
    }
    this.log('Tip: run in a wide interactive terminal for the full-screen dashboard (1-4 tabs, live tail).')
    return data
  }
}

function emptySummary(): UiSummary {
  return { requests: 0, served: 0, discounted: 0, discountUsd: 0, bill: 0, savings: 0, wouldHavePaid: 0, tokensIn: 0, tokensOut: 0, contextTrimmed: 0 }
}
