import { randomUUID } from 'node:crypto'
import { hostname } from 'node:os'

import { ByteApi } from './api'
import { DEFAULT_DASHBOARD_URL, getProfile, setProfile } from './config'
import { getToken, setToken } from './credentials'
import { ByteError } from './errors'
import * as ui from './ui'
import { openBrowser, sleep } from './util'

export interface LoginResult {
  email?: string
  org?: string
  expiresAt?: number
}

// Read an expiry (epoch ms) out of an approved/refresh payload. Accepts an explicit
// token_expires_at (ISO string or epoch ms/seconds) or a relative expires_in (seconds),
// and returns undefined when the server reports none, never inventing a lifetime.
export function expiryFromPayload(payload: any, now: number = Date.now()): number | undefined {
  if (!payload || typeof payload !== 'object') return undefined
  // cli/refresh sends `expires_at` (ISO); login payloads use `token_expires_at`/`expires_in`.
  const raw = payload.token_expires_at ?? payload.expires_at
  if (typeof raw === 'number' && Number.isFinite(raw)) {
    // Heuristic: 10-digit values are epoch seconds; larger are already ms.
    return raw < 1e12 ? Math.round(raw * 1000) : Math.round(raw)
  }
  if (typeof raw === 'string' && raw) {
    const parsed = Date.parse(raw)
    if (!Number.isNaN(parsed)) return parsed
  }
  const expiresIn = Number(payload.expires_in)
  if (Number.isFinite(expiresIn) && expiresIn > 0) return now + expiresIn * 1000
  return undefined
}

// Device-code login loop shared by `bytevion login` and the setup wizard. Prints the
// user code, opens the browser, and polls until approved/denied/expired.
//
// The poll fires immediately and then sleeps the server-provided interval before each
// subsequent attempt. We do not add our own slow-down on a `slow_down` reply: the server
// already widens its interval and re-reports it, so an extra client bump would double the
// wait. A single stable Idempotency-Key is sent on every poll so that, if the approved
// response is lost to a network drop, the next poll replays the same token instead of
// racing into an `expired_token`/consumed state.
export async function deviceLogin(opts: { baseUrl: string; profile: string; noBrowser?: boolean }): Promise<LoginResult> {
  const api = new ByteApi(opts.baseUrl)
  const start: any = await api.deviceStart(`byte-cli@${hostname()}`)
  const verifyUrl: string = start.verification_uri_complete || start.verification_uri
  const pollKey = randomUUID()

  await ui.note(`${ui.theme.bold(start.user_code)}\n\n${verifyUrl}`, 'Approve this device in your browser')
  if (!opts.noBrowser) {
    // openBrowser never throws now; a false return means no opener worked (common in a
    // locked-down/headless shell). Tell the user to open the URL manually instead of
    // silently appearing to hang while we poll.
    const opened = await openBrowser(verifyUrl).catch(() => false)
    if (!opened) {
      await ui.note(verifyUrl, 'Could not open a browser. Open this URL manually')
    }
  }

  const spin = await ui.spinner()
  spin.start('Waiting for approval…')
  let interval = (Number(start.interval) || 5) * 1000
  const deadline = Date.now() + (Number(start.expires_in) || 600) * 1000

  while (Date.now() < deadline) {
    try {
      const tok: any = await api.deviceToken(start.device_code, pollKey)
      const expiresAt = expiryFromPayload(tok)
      setToken(opts.profile, tok.access_token, expiresAt)
      setProfile(opts.profile, {
        base_url: opts.baseUrl,
        dashboard_url: getProfile(opts.profile).dashboard_url || DEFAULT_DASHBOARD_URL,
        org_id: tok.org?.id,
        org_name: tok.org?.name,
        email: tok.user?.email,
      })
      spin.stop('Signed in.')
      return { email: tok.user?.email, org: tok.org?.name, expiresAt }
    } catch (err) {
      const code = err instanceof ByteError ? err.code : ''
      if (code === 'authorization_pending' || code === 'slow_down') {
        // Defer entirely to the server cadence; slow_down just means "keep waiting".
      } else if (code === 'access_denied') {
        spin.stop('Authorization denied.')
        throw new ByteError('Authorization was denied in the dashboard.', 'BYTE_AUTH_DENIED', 3)
      } else if (code === 'expired_token') {
        spin.stop('Code expired.')
        throw new ByteError('The verification code expired. Run `bytevion login` again.', 'BYTE_AUTH_EXPIRED', 3)
      } else {
        spin.stop('Login failed.')
        throw err
      }
    }
    if (Date.now() >= deadline) break
    await sleep(interval)
  }
  spin.stop('Timed out.')
  throw new ByteError('Login timed out. Run `bytevion login` again.', 'BYTE_AUTH_TIMEOUT', 3)
}

// Renew the current session in place by exchanging the stored token for a fresh one,
// then persisting the new token and its expiry. Requires an existing signed-in token.
export async function renewLogin(opts: { baseUrl: string; profile: string }): Promise<LoginResult> {
  const token = getToken(opts.profile)
  if (!token) {
    throw new ByteError('Not signed in. Run `bytevion login` first.', 'BYTE_AUTH_REQUIRED', 3)
  }
  const api = new ByteApi(opts.baseUrl, token)
  const res: any = await api.cliRefresh()
  // cli/refresh returns {token, expires_at} and REVOKES the old token; read `token` first so the
  // session actually rotates. The old `res.access_token || token` kept the now-revoked token, so
  // the next request 401'd and the user was locked out until a manual `bytevion login`.
  const newToken: string = res.token || res.access_token || token
  const expiresAt = expiryFromPayload(res)
  setToken(opts.profile, newToken, expiresAt)
  const profile = getProfile(opts.profile)
  return { email: res.user?.email ?? profile.email, org: res.org?.name ?? profile.org_name, expiresAt }
}

// Headless, side-effect-only session refresh used by BaseCommand for transparent renewal
// (inside the expiry window, or on a 401 rejection). Exchanges the stored token via the
// retry-safe cliRefresh route and persists the new token + expiry, returning the fresh token.
// Unlike renewLogin it prints nothing and resolves to undefined when there is no stored token
// to renew, so the caller can fall through to the current credential. The cliRefresh() error
// (e.g. a hard 401 on the refresh itself) propagates so the caller can swallow it explicitly.
export async function silentRefresh(opts: { baseUrl: string; profile: string }): Promise<string | undefined> {
  const token = getToken(opts.profile)
  if (!token) return undefined
  const api = new ByteApi(opts.baseUrl, token)
  const res: any = await api.cliRefresh()
  // Only persist when the refresh actually rotated the token. A malformed/partial 2xx body
  // (no `token`) must not re-stamp: setToken would wipe the tracked expiry (undefined clears it),
  // killing the proactive-renew window and the expiry nudge, while keeping the same old token.
  const fresh: string | undefined = res?.token || res?.access_token
  if (typeof fresh === 'string' && fresh) {
    setToken(opts.profile, fresh, expiryFromPayload(res))
    return fresh
  }
  return token
}
