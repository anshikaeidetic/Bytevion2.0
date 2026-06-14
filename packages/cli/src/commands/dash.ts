import { BaseCommand } from '../base'
import { getProfile } from '../lib/config'
import { fmtUsd, sparkline } from '../lib/output'
import { computeAscii, cumulative, renderDashIsland, savingsRatePerReq, useInk, type DashData, type DashLayer, type DashRequest } from '../lib/tui'
import {
  fmtBcu,
  fmtPricePerMtok,
  savingsStatusLabel,
  summaryRevenue,
  type SummaryRevenue,
} from './bill'

// BV-074: a single-flight wrapper. The dashboard's refresh port is called once per tick; against
// a slow gateway a tick can fire before the previous load resolved, which (with the old code)
// started a fresh fan-out of API calls every tick - request amplification. makeInFlightGuard
// coalesces concurrent calls into ONE outstanding promise: while a call is running, every
// further call returns that same promise; the guard clears once it settles so the next tick
// starts a fresh load. Generic + exported so the coalescing behavior is unit-tested directly.
export function makeInFlightGuard<T>(fn: () => Promise<T>): () => Promise<T> {
  let inFlight: Promise<T> | null = null
  return () => {
    if (inFlight) return inFlight
    const p = fn().finally(() => {
      // Clear only if the guard still points at THIS call, so a fast later call is not cleared
      // by an earlier settling one.
      if (inFlight === p) inFlight = null
    })
    inFlight = p
    return p
  }
}

export default class Dash extends BaseCommand {
  static description = 'Live terminal dashboard: BCUs, confidence-labelled savings, recent requests, optimizations, and gateway health.'

  static aliases = ['monitor', 'top']

  // The Wave-4 revenue/BCU snapshot read off the dashboard summary. Kept off the shared DashData
  // type (which the Ink island also consumes) so the TUI contract is untouched; the plain-text
  // render reads it to surface the BCU headline + the confidence-labelled savings split. An OLD
  // server yields an all-zero snapshot, so the new lines render neutrally rather than breaking.
  private revenue: SummaryRevenue = summaryRevenue(undefined)

  // BV-074: the most recent successfully-loaded snapshot. A failed refresh falls back to this so
  // the dashboard never tears down on a transient gateway blip.
  private lastData: DashData = this.emptyDash()

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Dash)
    // BV-074: wrap the loader in a single-flight guard so overlapping refresh ticks (slow
    // gateway) coalesce into one fetch fan-out instead of amplifying requests every tick.
    const guardedLoad = makeInFlightGuard(() =>
      this.loadDash(flags).then((d) => {
        this.lastData = d
        return d
      }),
    )
    let data: DashData
    try {
      data = await guardedLoad()
    } catch {
      data = this.emptyDash()
    }

    if (useInk({ json: this.jsonEnabled() })) {
      const res = await renderDashIsland({
        data,
        ports: {
          // Each tick goes through the in-flight guard: a refresh already running is reused (no
          // new fan-out); a failed refresh resolves to the last good snapshot.
          refresh: async () => {
            try {
              return await guardedLoad()
            } catch {
              return this.lastData
            }
          },
        },
        ascii: computeAscii(),
        plainColor: Boolean(process.env.NO_COLOR),
        version: this.config.version,
      })
      if (res.status !== 'fallback') return data
    }

    if (this.jsonEnabled()) return data
    this.log(this.renderText(data))
    return data
  }

  private emptyDash(): DashData {
    return { gateway: 'unknown', requests: 0, cacheHitRate: 0, savedTotal: 0, tokensTotal: 0, costTotal: 0, savingsSeries: [], providers: 0, models: 0, recent: [], layers: [] }
  }

  private async loadDash(flags: Record<string, any>): Promise<DashData> {
    const api = this.api(flags)
    const out = this.emptyDash()
    const settle = async <T>(p: Promise<T>): Promise<T | undefined> => {
      try {
        return await p
      } catch {
        return undefined
      }
    }
    const [summary, usage, opt, reqs, health] = await Promise.all([
      settle(api.dashboard()),
      settle(api.usage('day')),
      settle(api.optShow()),
      settle(api.requests()),
      settle(api.health()),
    ])

    const s: any = summary ?? {}
    out.requests = Number(s.total_requests ?? s.requests ?? 0)
    out.savedTotal = Number(s.total_savings_usd ?? s.savings_usd ?? 0)
    // Dashboard summary emits cost_byte_usd + tokens_in/tokens_out (no byte_cost_usd/total_tokens);
    // reading the wrong keys made dash show $0 cost and 0 tokens over real traffic.
    out.costTotal = Number(s.cost_byte_usd ?? s.byte_cost_usd ?? s.cost_usd ?? 0)
    out.tokensTotal = Number(s.tokens_in ?? 0) + Number(s.tokens_out ?? 0) || Number(s.total_tokens ?? s.tokens ?? 0)
    out.providers = Number(s.providers ?? s.connections ?? 0)
    out.models = Number(s.models ?? s.enabled_models ?? 0)
    // Capture the Wave-4 revenue block + confidence split for the text render. Defensive: an OLD
    // server with no `revenue` block yields a zero snapshot, never throwing.
    this.revenue = summaryRevenue(s)
    try {
      out.email = getProfile(this.profileFrom(flags)).email
    } catch {
      out.email = undefined
    }

    const h: any = health ?? {}
    out.gateway = h.status === 'ready' || h.status === 'ok' ? 'healthy' : h.status ? 'down' : 'unknown'

    const buckets: any[] = Array.isArray((usage as any)?.buckets) ? (usage as any).buckets : Array.isArray(usage) ? (usage as any[]) : Array.isArray((usage as any)?.series) ? (usage as any).series : []
    const perBucket = buckets.map((b) => Number(b.savings_usd ?? b.savings ?? 0))
    // Cost burn-down: the sparkline shows cumulative dollars saved over the window, so it
    // climbs as savings accrue (an up-and-right burn-up of money kept). Falls back to the
    // summary's running total so a single empty bucket window still shows the headline.
    out.savingsSeries = cumulative(perBucket)
    const totalReq = buckets.reduce((n, b) => n + Number(b.requests ?? 0), 0)
    const cached = buckets.reduce((n, b) => n + Number(b.cached ?? b.cache_hits ?? 0), 0)
    let hitRate = totalReq ? cached / totalReq : Number(s.cache_hit_rate ?? s.cache_hit_rate_pct ?? 0)
    if (hitRate > 1) hitRate = hitRate / 100 // some summaries report a percentage, not a fraction
    out.cacheHitRate = Math.max(0, Math.min(1, hitRate))
    if (!out.requests && totalReq) out.requests = totalReq

    const o: any = opt ?? {}
    out.mode = String(o.summary?.default_mode ?? o.settings?.default_mode ?? o.default_mode ?? 'maximum')
    const layers: any[] = Array.isArray(o.layers) ? o.layers : []
    out.layers = layers.map((l): DashLayer => ({ label: String(l.plain_label ?? l.label ?? l.key ?? 'layer'), active: Boolean(l.enabled ?? l.active ?? l.status === 'active') }))

    const list: any[] = Array.isArray((reqs as any)?.requests) ? (reqs as any).requests : Array.isArray(reqs) ? (reqs as any[]) : []
    out.recent = list.slice(0, 8).map((r): DashRequest => ({
      model: String(r.model ?? r.selected_alias ?? r.routed_model ?? r.alias ?? '—'),
      status: String(r.status ?? 'ok'),
      latencyMs: Number(r.total_latency_ms ?? r.latency_ms ?? 0),
      tokens: Number(r.tokens_in ?? 0) + Number(r.tokens_out ?? 0) || Number(r.tokens ?? 0),
      cache: r.cache_hit ? String(r.cache_hit_type ?? 'hit') : '',
    }))
    if (!out.tokensTotal) out.tokensTotal = out.recent.reduce((n, r) => n + r.tokens, 0)
    // When the bucket window summed to nothing but the summary carries a running total, seed
    // a flat burn-down at that total so the headline and sparkline stay consistent.
    const bucketTotal = out.savingsSeries.length ? out.savingsSeries[out.savingsSeries.length - 1] : 0
    if (out.savedTotal > 0 && bucketTotal === 0) out.savingsSeries = [out.savedTotal]
    return out
  }

  private renderText(d: DashData): string {
    const plain = Boolean(process.env.NO_COLOR) || process.env.BYTE_PLAIN === '1'
    return renderDashText(d, this.revenue, { plain })
  }
}

// Pure text render of the dashboard, extracted so BV-059's money formatting is unit-tested
// directly (no oclif command instantiation). Every dollar value flows through the shared fmtUsd
// from lib/output.ts so dash agrees with requests/metrics/usage/compare for the same number; the
// per-request micro-rate keeps its higher precision (it is not a ledger dollar amount).
export function renderDashText(d: DashData, rev: SummaryRevenue, opts: { plain: boolean }): string {
  const rate = savingsRatePerReq(d.savedTotal, d.requests)
  // The confidence split behind the savings number, so the headline proof is qualified.
  const split = `${savingsStatusLabel('verified')} ${rev.verifiedSavingsRequests} · ${savingsStatusLabel('sampled')} ${rev.sampledSavingsRequests} · ${savingsStatusLabel('estimated')} ${rev.estimatedSavingsRequests}`
  const lines = [
    `bytevion dash - gateway ${d.gateway}, mode ${d.mode ?? 'maximum'}`,
    // BCUs are the headline unit; the customer bill + effective $/MTok sit beside it.
    `BCUs ${fmtBcu(rev.bcuTotal)} · bill ${fmtUsd(rev.customerBillUsd)} · $/MTok ${fmtPricePerMtok(rev.effectivePricePerMtok)}`,
    // BV-059: money goes through the shared fmtUsd so dash matches requests/metrics/usage/compare
    // (was a bespoke toFixed(4) that disagreed with every other surface for the same value).
    `saved ${fmtUsd(d.savedTotal)} (proof: ${split}) · requests ${d.requests} · cache ${Math.round(d.cacheHitRate * 100)}% · tokens ${d.tokensTotal}`,
    `optimizations ${d.layers.filter((l) => l.active).length}/${d.layers.length} active · providers ${d.providers} · models ${d.models}`,
  ]
  // Cost burn-down: cumulative saved as a sparkline plus a per-request savings rate.
  if (d.savingsSeries.some((v) => v > 0) || d.savedTotal > 0) {
    const spark = sparkline(d.savingsSeries, opts.plain)
    // BV-059: shared fmtUsd for the saved total here too. The per-request rate keeps its higher
    // 6-dp precision (a micro-rate, not a ledger dollar value, so out of scope for the money
    // reconciliation).
    lines.push(`burn-down ${spark}  ${fmtUsd(d.savedTotal)} saved · $${rate.toFixed(6)}/req`)
  }
  if (d.recent.length) {
    lines.push('recent:')
    for (const r of d.recent.slice(0, 8)) lines.push(`  ${r.model}  ${r.latencyMs}ms  ${r.tokens}tok  ${r.cache ?? ''}`)
  }
  return lines.join('\n')
}
