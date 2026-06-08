import { Flags } from '@oclif/core'

import { BaseCommand } from '../base'
import { deviceLogin, renewLogin } from '../lib/auth'
import * as ui from '../lib/ui'

// Render an absolute expiry (epoch ms) as a short, human "in N day(s)" phrase.
function expiryPhrase(expiresAt?: number): string | undefined {
  if (expiresAt === undefined) return undefined
  const remaining = expiresAt - Date.now()
  if (remaining <= 0) return 'already expired'
  const days = Math.max(1, Math.ceil(remaining / (24 * 60 * 60 * 1000)))
  return `in ${days} day(s)`
}

export default class Login extends BaseCommand {
  static description = 'Sign in from this terminal by approving a device code in the dashboard.'

  static examples = ['<%= config.bin %> login', '<%= config.bin %> login --no-browser', '<%= config.bin %> login --renew']

  static flags = {
    'no-browser': Flags.boolean({ description: 'Do not open the browser automatically' }),
    renew: Flags.boolean({ description: 'Renew the current session without re-approving a device code' }),
  }

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Login)
    const profile = this.profileFrom(flags)
    const base = this.baseUrlFrom(flags)

    if (flags.renew) {
      const res = await renewLogin({ baseUrl: base, profile })
      const phrase = expiryPhrase(res.expiresAt)
      if (!this.jsonEnabled()) {
        await ui.log.success(`Session renewed${phrase ? ` (expires ${phrase})` : ''}.`)
      }
      return { status: 'renewed', email: res.email, org: res.org, profile, expires_at: res.expiresAt }
    }

    const res = await deviceLogin({ baseUrl: base, profile, noBrowser: flags['no-browser'] })
    const phrase = expiryPhrase(res.expiresAt)
    if (!this.jsonEnabled()) {
      await ui.log.success(
        `Signed in as ${res.email} (org: ${res.org})${phrase ? `, session expires ${phrase}` : ''}. Next: bytevion setup`,
      )
    }
    return { status: 'signed_in', email: res.email, org: res.org, profile, expires_at: res.expiresAt }
  }
}
