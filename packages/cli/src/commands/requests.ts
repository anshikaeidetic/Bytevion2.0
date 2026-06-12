import { Flags } from '@oclif/core'

import { BaseCommand } from '../base'
import { fmtBucket, fmtNum, fmtUsd, num, renderTable } from '../lib/output'

// Default page size when --limit is omitted: enough to scan recent activity without paging.
const DEFAULT_LIMIT = 25

export default class Requests extends BaseCommand {
  static description = 'List recent requests routed through your Byte gateway (id, model, status, latency, tokens, cost, savings).'

  static examples = [
    '<%= config.bin %> requests',
    '<%= config.bin %> requests --limit 50',
    '<%= config.bin %> requests --json',
  ]

  static flags = {
    limit: Flags.integer({ description: 'Maximum number of recent requests to show', min: 1, default: DEFAULT_LIMIT }),
  }

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Requests)
    await this.requireToken(flags)
    // api.requests() takes a { limit } passthrough; the server paginates and returns the
    // rich list rows. --json returns the response verbatim for scripting.
    const res: any = await this.api(flags).requests({ limit: flags.limit })
    if (this.jsonEnabled()) return res

    const list = extractRequests(res)
    if (!list.length) {
      this.log('No requests yet. Send one through your Byte key, then check back.')
      return res
    }

    // renderTable falls back to TSV automatically when piped / NO_COLOR / BYTE_PLAIN, so this
    // one call serves both an interactive table and a machine-pipeable stream.
    this.log(
      renderTable(
        ['ID', 'When', 'Model', 'Status', 'Latency', 'Tokens', 'Cost', 'Saved', 'Provenance'],
        list.map((r) => [
          idOf(r),
          fmtBucket(r.received_at ?? r.created_at),
          modelOf(r),
          String(r.status ?? '-'),
          latencyOf(r),
          fmtNum(tokensOf(r)),
          fmtUsd(costOf(r)),
          fmtUsd(num(r.savings_usd)),
          cacheOf(r),
        ]),
      ),
    )
    return res
  }
}

// Both response shapes the list route can return: the paginated `{ requests: [...] }` object
// (when a page is requested) and the bare RequestOut[] array (the unpaged default). Either
// way we end up with a flat list of request rows.
export function extractRequests(res: unknown): any[] {
  if (Array.isArray((res as any)?.requests)) return (res as any).requests
  if (Array.isArray(res)) return res as any[]
  return []
}

function idOf(r: any): string {
  return String(r.id ?? r.request_id ?? '-')
}

// The routed model first (what actually served the request), falling back to the requested
// alias and the bare RequestOut `alias` field for the unpaged shape.
function modelOf(r: any): string {
  return String(r.model ?? r.routed_model ?? r.selected_alias ?? r.requested_model ?? r.alias ?? '-')
}

function latencyOf(r: any): string {
  const ms = num(r.total_latency_ms ?? r.latency_ms)
  return ms ? `${Math.round(ms)}ms` : '-'
}

function tokensOf(r: any): number {
  const io = num(r.tokens_in) + num(r.tokens_out)
  return io || num(r.tokens)
}

// Byte's billed cost where the rich row exposes it, else the plain cost_usd.
function costOf(r: any): number {
  return num(r.byte_cost_usd ?? r.cost_byte_usd ?? r.cost_usd)
}

// Provenance: served = answered without a provider call (the only honest "cached");
// discounted = the provider billed cached input at its own reduced rate; trimmed rides
// along when Byte deleted transcript content. Empty for a plain full-price request.
export function cacheOf(r: any): string {
  const parts: string[] = []
  if (r.cache_hit) parts.push(`served:${String(r.cache_hit_type ?? 'response')}`)
  if (num(r.provider_cached_tokens) > 0) parts.push('discounted')
  if (num(r.context_trimmed_tokens) > 0) parts.push('trimmed')
  return parts.join(' ')
}
