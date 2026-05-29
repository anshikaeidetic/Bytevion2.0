import { hostname } from 'node:os'

import { ByteApi } from './api'
import { DEFAULT_DASHBOARD_URL, getProfile, setProfile } from './config'
import { setToken } from './credentials'
import { ByteError } from './errors'
import * as ui from './ui'
import { openBrowser, sleep } from './util'

export interface LoginResult {
  email?: string
  org?: string
}

// Device-code login loop shared by `byte login` and the setup wizard. Prints the
// user code, opens the browser, and polls with backoff until approved/denied/expired.
export async function deviceLogin(opts: { baseUrl: string; profile: string; noBrowser?: boolean }): Promise<LoginResult> {
  const api = new ByteApi(opts.baseUrl)
  const start: any = await api.deviceStart(`byte-cli@${hostname()}`)
  const verifyUrl: string = start.verification_uri_complete || start.verification_uri

  await ui.note(`${ui.theme.bold(start.user_code)}\n\n${verifyUrl}`, 'Approve this device in your browser')
  if (!opts.noBrowser) {
    try {
      await openBrowser(verifyUrl)
    } catch {
      // user can open the URL manually
    }
  }

  const spin = await ui.spinner()
  spin.start('Waiting for approval…')
  let interval = (Number(start.interval) || 5) * 1000
  const deadline = Date.now() + (Number(start.expires_in) || 600) * 1000

  while (Date.now() < deadline) {
    await sleep(interval)
    try {
      const tok: any = await api.deviceToken(start.device_code)
      setToken(opts.profile, tok.access_token)
      setProfile(opts.profile, {
        base_url: opts.baseUrl,
        dashboard_url: getProfile(opts.profile).dashboard_url || DEFAULT_DASHBOARD_URL,
        org_id: tok.org?.id,
        org_name: tok.org?.name,
        email: tok.user?.email,
      })
      spin.stop('Signed in.')
      return { email: tok.user?.email, org: tok.org?.name }
    } catch (err) {
      const code = err instanceof ByteError ? err.code : ''
      if (code === 'authorization_pending') continue
      if (code === 'slow_down') {
        interval += 5000
        continue
      }
      if (code === 'access_denied') {
        spin.stop('Authorization denied.')
        throw new ByteError('Authorization was denied in the dashboard.', 'BYTE_AUTH_DENIED', 3)
      }
      if (code === 'expired_token') {
        spin.stop('Code expired.')
        throw new ByteError('The verification code expired. Run `byte login` again.', 'BYTE_AUTH_EXPIRED', 3)
      }
      spin.stop('Login failed.')
      throw err
    }
  }
  spin.stop('Timed out.')
  throw new ByteError('Login timed out. Run `byte login` again.', 'BYTE_AUTH_TIMEOUT', 3)
}
