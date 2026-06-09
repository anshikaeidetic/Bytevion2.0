import { BaseCommand } from '../base'
import { getByteKey, getToken } from '../lib/credentials'
import { ByteError } from '../lib/errors'
import { friendlyError } from '../lib/friendly'

interface Check {
  name: string
  ok: boolean
  detail: string
  // Latency of the probe in milliseconds, when the check made a network call.
  latencyMs?: number
  // The exact command to run when this check fails. Sourced from friendly.ts so the
  // remediation vocabulary stays identical to the one error panels use.
  next?: string
  // The exit code this check contributes when it FAILS (BV-069). doctor's overall exit is the
  // worst (highest-severity) failing check's code, so a caller can distinguish "offline" (5)
  // from "not configured" (4) from "auth" (3) instead of always getting 4.
  exitCode?: number
}

// The remediation for an offline gateway when we are ALREADY inside `doctor` (BV-069): pointing at
// `bytevion doctor` from doctor itself is circular. Tell the user the actionable real-world step.
export const OFFLINE_IN_DOCTOR_NEXT = 'check your network / the base URL (bytevion config), then retry'

// Severity rank for the doctor exit codes, worst-first. Used to pick the overall exit from the set
// of failing checks: a transient offline (5) outranks a not-configured (4), which outranks an auth
// failure (3). Anything not listed is treated as the mildest. Exported for the unit test.
export const DOCTOR_EXIT_SEVERITY: Record<number, number> = { 5: 4, 6: 3, 4: 2, 3: 1 }

// Derive doctor's overall exit code from the checks (BV-069): 0 when everything passed, else the
// highest-severity failing check's exitCode (defaulting a code-less failure to 4, the historical
// not-configured value, so behavior never regresses for a check that did not annotate a code).
export function worstExit(checks: Check[]): number {
  let worst = 0
  let worstRank = -1
  for (const c of checks) {
    if (c.ok) continue
    const code = c.exitCode ?? 4
    const rank = DOCTOR_EXIT_SEVERITY[code] ?? 0
    if (rank > worstRank) {
      worstRank = rank
      worst = code
    }
  }
  return worst
}

// Largest tolerable clock difference before a request's signed timestamps risk being
// rejected. Past this the gateway can read a request as replayed or future-dated, so we
// warn loudly and point at the fix (sync the system clock).
const SKEW_WARN_MS = 5_000

// A runnable upgrade instruction. There is no `bytevion upgrade` subcommand, so the
// compatibility check points at the real global-reinstall line (the CLI ships on npm).
export const UPGRADE_INSTRUCTION = 'npm i -g @bytevion/cli@latest'

// Resolve the actionable next command for a failed probe from a BYTE_* code, reusing the
// same remediation map as the error panels. Falls back to `bytevion doctor` (never empty).
export function nextFor(code: string): string {
  return friendlyError(new ByteError('', code)).next
}

// Compare the CLI's semver against whatever the server reports. Only the MAJOR component
// gates compatibility: a newer server minor/patch is fine, a major mismatch means the
// wire contract may have moved. Returns ok=true (with a note) whenever either side is
// unknown so a server that does not yet publish a version is never a failure.
export function compatStatus(cli: string, server: string | undefined): { ok: boolean; detail: string; next?: string } {
  const major = (v: string): number | undefined => {
    const m = /(\d+)/.exec(String(v || '').trim())
    return m ? Number(m[1]) : undefined
  }
  if (!server) return { ok: true, detail: `cli ${cli}; server version not reported` }
  const a = major(cli)
  const b = major(server)
  if (a === undefined || b === undefined) return { ok: true, detail: `cli ${cli}; server ${server}` }
  if (a === b) return { ok: true, detail: `cli ${cli} ↔ server ${server} compatible` }
  // There is no `bytevion upgrade` subcommand; point at the real install line so the
  // remediation is runnable. The CLI ships on npm; a global reinstall pulls the latest.
  const next = a < b ? UPGRADE_INSTRUCTION : 'update the gateway, or pin an older CLI'
  return { ok: false, detail: `cli ${cli} vs server ${server} (major mismatch)`, next }
}

// Clock skew between this machine and the gateway. `serverMs` is the server's Date header
// in epoch ms; `localMs` is local time captured right after the response. A skew over the
// warn threshold fails the check (a wrong local clock breaks signed-request validation).
export function skewStatus(localMs: number, serverMs: number | undefined): { ok: boolean; detail: string; next?: string } {
  if (!serverMs || !Number.isFinite(serverMs)) return { ok: true, detail: 'server time not reported' }
  const skew = localMs - serverMs
  const abs = Math.abs(skew)
  const human = `${skew >= 0 ? '+' : '−'}${Math.round(abs)}ms`
  if (abs <= SKEW_WARN_MS) return { ok: true, detail: `${human} (within ${SKEW_WARN_MS}ms)` }
  return {
    ok: false,
    detail: `${human}; local clock is ${skew > 0 ? 'ahead of' : 'behind'} the gateway`,
    next: 'sync your system clock (enable automatic time)',
  }
}

// Decide whether a /v1/models listing proves the gateway can actually serve a request.
// The gateway returns ONLY enabled aliases; when none are enabled it emits a single
// synthetic `byte-router-auto` placeholder. So "can serve" means: at least one model, and
// not merely that lone placeholder.
const SYNTHETIC_MODEL = 'byte-router-auto'
export function canServe(models: any): { ok: boolean; detail: string; next?: string } {
  const data: any[] = Array.isArray(models?.data) ? models.data : Array.isArray(models) ? models : []
  const ids = data.map((m) => String(m?.id ?? m?.model ?? '')).filter(Boolean)
  if (ids.length === 0) {
    return { ok: false, detail: 'no models returned', next: nextFor('BYTE_ALIAS_NOT_CONFIGURED') }
  }
  const real = ids.filter((id) => id !== SYNTHETIC_MODEL)
  if (real.length === 0) {
    return { ok: false, detail: 'no enabled model (only the auto placeholder)', next: nextFor('BYTE_ALIAS_NOT_CONFIGURED') }
  }
  return { ok: true, detail: `${real.length} enabled model(s)` }
}

export default class Doctor extends BaseCommand {
  static description = 'Check connectivity, auth, provider, and gateway health in one shot.'

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Doctor)
    const profile = this.profileFrom(flags)
    const api = this.api(flags)
    const checks: Check[] = []
    const base = this.baseUrlFrom(flags)
    checks.push({ name: 'API base URL', ok: true, detail: base })

    // Time every network probe so a slow-but-up gateway is visible (latency is extra
    // signal; it never changes whether a check passes).
    const timed = async <T>(p: Promise<T>): Promise<{ value?: T; err?: any; ms: number }> => {
      const start = Date.now()
      try {
        const value = await p
        return { value, ms: Date.now() - start }
      } catch (err) {
        return { err, ms: Date.now() - start }
      }
    }

    let serverVersion: string | undefined
    const health = await timed(api.health())
    if (health.err) {
      // BV-069: the offline-in-doctor remediation is NOT "bytevion doctor" (circular). Point at the
      // real fix, and contribute exit 5 (offline) so the overall code distinguishes offline from
      // a not-configured 4.
      checks.push({ name: 'API reachable', ok: false, detail: health.err?.message ?? 'unreachable', latencyMs: health.ms, next: OFFLINE_IN_DOCTOR_NEXT, exitCode: 5 })
    } else {
      const h: any = health.value ?? {}
      serverVersion = h.version ?? h.server_version ?? h.api_version ?? h.build ?? undefined
      checks.push({ name: 'API reachable', ok: true, detail: String(h.status ?? 'ok'), latencyMs: health.ms })
    }

    // CLI ↔ server compatibility. Extra info: never fails unless a clear major mismatch.
    {
      const c = compatStatus(this.config.version, serverVersion)
      // A major-version mismatch is a real config problem (exit 4), not transient.
      checks.push({ name: 'CLI/server compatibility', ok: c.ok, detail: c.detail, next: c.ok ? undefined : c.next, exitCode: 4 })
    }

    // Clock skew. serverTime() reads the last response's Date header (Agent A's helper);
    // if it is unavailable for any reason we skip the check rather than fail.
    {
      let serverMs: number | undefined
      try {
        const st = (api as any).serverTime
        if (typeof st === 'function') {
          const t = st.call(api)
          serverMs = typeof t === 'number' ? t : undefined
        }
      } catch {
        serverMs = undefined
      }
      const c = skewStatus(Date.now(), serverMs)
      checks.push({ name: 'Clock skew', ok: c.ok, detail: c.detail, next: c.ok ? undefined : c.next })
    }

    const token = getToken(profile)
    if (token) {
      const me = await timed(api.me())
      if (me.err) {
        // A rejected token is an auth failure (exit 3); an unreachable server is offline (exit 5).
        const offline = me.err?.status === undefined || me.err?.status === 0
        checks.push({
          name: 'Authenticated',
          ok: false,
          detail: me.err?.message ?? 'invalid token',
          latencyMs: me.ms,
          next: offline ? OFFLINE_IN_DOCTOR_NEXT : nextFor('BYTE_AUTH_REQUIRED'),
          exitCode: offline ? 5 : 3,
        })
      } else {
        const m: any = me.value ?? {}
        checks.push({ name: 'Authenticated', ok: true, detail: `${m.user?.email} / ${m.org?.name}`, latencyMs: me.ms })
      }

      const prov = await timed(api.providersList())
      if (prov.err) {
        checks.push({ name: 'Provider configured', ok: false, detail: prov.err?.message ?? 'error', latencyMs: prov.ms, next: nextFor('BYTE_MODEL_FETCH_FAILED'), exitCode: 4 })
      } else {
        const p: any = prov.value ?? {}
        const n = (p.connections ?? p ?? []).length
        checks.push({ name: 'Provider configured', ok: n > 0, detail: `${n} connection(s)`, latencyMs: prov.ms, next: n > 0 ? undefined : nextFor('BYTE_ALIAS_NOT_CONFIGURED'), exitCode: 4 })
      }
    } else {
      checks.push({ name: 'Authenticated', ok: false, detail: 'no token', next: nextFor('BYTE_AUTH_REQUIRED'), exitCode: 3 })
    }

    const key = getByteKey(profile)
    if (key) {
      const models = await timed(api.models(key))
      if (models.err) {
        // A non-401 here means the key was accepted but listing failed for another reason;
        // a 401 is a genuinely rejected key.
        const rejected = models.err?.status === 401
        checks.push({
          name: 'Gateway key valid',
          ok: !rejected,
          detail: models.err?.message ?? 'error',
          latencyMs: models.ms,
          next: rejected ? nextFor('BYTE_KEY_REQUIRED') : OFFLINE_IN_DOCTOR_NEXT,
          exitCode: rejected ? 4 : 5,
        })
      } else {
        checks.push({ name: 'Gateway key valid', ok: true, detail: 'byte key accepted', latencyMs: models.ms })
        // Real can-serve check: the listing has to carry at least one ENABLED model, not
        // just the synthetic auto placeholder the gateway returns when none are enabled.
        const cs = canServe(models.value)
        checks.push({ name: 'Can serve a request', ok: cs.ok, detail: cs.detail, next: cs.ok ? undefined : cs.next, exitCode: 4 })
      }
    } else {
      checks.push({ name: 'Gateway key', ok: false, detail: 'no Byte key', next: nextFor('BYTE_KEY_REQUIRED'), exitCode: 4 })
    }

    const healthy = checks.every((c) => c.ok)
    if (!this.jsonEnabled()) {
      for (const c of checks) {
        const lat = c.latencyMs === undefined ? '' : ` (${c.latencyMs}ms)`
        this.log(`${c.ok ? 'OK  ' : 'FAIL'} ${c.name}: ${c.detail}${lat}`)
        if (!c.ok && c.next) this.log(`     next: ${c.next}`)
      }
    }
    // BV-069: the overall exit is the worst failing check's code (offline 5 > upstream 6-rank >
    // not-configured 4 > auth 3), not a blanket 4, so a caller can branch on WHY doctor failed.
    const exit = worstExit(checks)
    if (exit !== 0) process.exitCode = exit
    return { healthy, exit, checks }
  }
}
