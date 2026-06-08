import { BaseCommand } from '../base'
import { getProfile, profileName } from '../lib/config'
import { getByteKey, getByteKeyPrefix, getToken, getTokenExpiry } from '../lib/credentials'

// A local-only snapshot of the current profile plus one cheap, best-effort health ping.
// Unlike whoami/config it NEVER requires a token and NEVER throws when signed out: it is the
// command you run first to see "where am I and is the gateway up?" without authenticating.
export default class Status extends BaseCommand {
  static description = 'Show a quick local snapshot (profile, sign-in, key, org, base URL, expiry) plus a best-effort gateway ping. Works signed out.'

  static examples = ['<%= config.bin %> status', '<%= config.bin %> status --json']

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Status)
    const profile = profileName(flags.profile)
    const p = getProfile(profile)
    const base = this.baseUrlFrom(flags)

    // All of this is read from disk/env only; no network, no token requirement.
    const token = getToken(profile)
    const key = getByteKey(profile)
    // Prefers the live key's derived prefix, falling back to a recorded prefix (keys use).
    const keyPrefix = getByteKeyPrefix(profile)
    const expiry = getTokenExpiry(profile)
    const daysRemaining = expiry !== undefined ? Math.ceil((expiry - Date.now()) / (24 * 60 * 60 * 1000)) : undefined

    // One cheap health ping. Best-effort: a failure (offline, signed out, partial outage)
    // resolves to a status string rather than throwing, so `status` always prints.
    const ping = await this.pingGateway(flags)

    const snapshot = {
      profile,
      signed_in: Boolean(token),
      has_key: Boolean(key),
      key_suffix: keyPrefix ? keyPrefix.slice(-4) : undefined,
      org: p.org_name ? { id: p.org_id, name: p.org_name } : undefined,
      email: p.email,
      base_url: base,
      dashboard_url: p.dashboard_url,
      token_expires_at: expiry,
      days_remaining: daysRemaining,
      gateway: ping.status,
      gateway_latency_ms: ping.ms,
    }

    if (this.jsonEnabled()) return snapshot

    const lines: Array<[string, string]> = [
      ['Profile', profile],
      ['Signed in', token ? 'yes' : 'no'],
      ['Byte key', key ? (snapshot.key_suffix ? `…${snapshot.key_suffix}` : 'yes') : 'no'],
      ['Org', p.org_name ? `${p.org_name}${p.org_id !== undefined ? ` (id ${p.org_id})` : ''}` : '-'],
      ['Email', p.email ?? '-'],
      ['API', base],
      ['Gateway', ping.ms !== undefined ? `${ping.status} (${ping.ms}ms)` : ping.status],
    ]
    if (daysRemaining !== undefined) {
      lines.push(['Session', daysRemaining > 0 ? `expires in ${daysRemaining} day(s)` : 'expired, run `bytevion login --renew`'])
    }
    const width = Math.max(...lines.map(([k]) => k.length))
    this.log(lines.map(([k, v]) => `${(k + ':').padEnd(width + 2)}${v}`).join('\n'))

    // A gentle, non-blocking nudge toward the next step when something is missing.
    if (!token) this.log('\nNot signed in. Run `bytevion login` to connect.')
    else if (!key) this.log('\nNo Byte key for this profile. Run `bytevion keys create` or `bytevion init`.')
    return snapshot
  }

  // GET /v1/health with a short timeout, swallowing every error into a status string so this
  // command can never fail. Returns 'healthy' | 'down' | 'unknown' plus the round-trip ms.
  private async pingGateway(flags: Record<string, any>): Promise<{ status: string; ms?: number }> {
    const api = this.api(flags, { auth: false })
    const start = Date.now()
    try {
      const h: any = await api.health()
      const ms = Date.now() - start
      const ok = h?.status === 'ready' || h?.status === 'ok'
      return { status: ok ? 'healthy' : h?.status ? String(h.status) : 'unknown', ms }
    } catch {
      return { status: 'unreachable', ms: Date.now() - start }
    }
  }
}
