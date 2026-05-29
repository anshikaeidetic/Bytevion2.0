import { Flags } from '@oclif/core'
import { hostname } from 'node:os'

import { BaseCommand } from '../base'
import { ByteApi } from '../lib/api'
import { DEFAULT_DASHBOARD_URL, getProfile, setProfile } from '../lib/config'
import { setToken } from '../lib/credentials'
import { ByteError } from '../lib/errors'
import { openBrowser, sleep } from '../lib/util'

export default class Login extends BaseCommand {
  static description = 'Sign in from this terminal by approving a device code in the dashboard.'

  static examples = ['<%= config.bin %> login', '<%= config.bin %> login --no-browser']

  static flags = {
    'no-browser': Flags.boolean({ description: 'Do not try to open the browser automatically' }),
  }

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Login)
    const profile = this.profileFrom(flags)
    const base = this.baseUrlFrom(flags)
    const api = new ByteApi(base)

    const start: any = await api.deviceStart(`byte-cli@${hostname()}`)
    const verifyUrl: string = start.verification_uri_complete || start.verification_uri

    this.log('')
    this.log('  Approve this terminal in your browser:')
    this.log(`    ${verifyUrl}`)
    this.log('')
    this.log(`  Verification code: ${start.user_code}`)
    this.log('')

    if (!flags['no-browser']) {
      try {
        await openBrowser(verifyUrl)
      } catch {
        // user can open manually
      }
    }

    let interval = (Number(start.interval) || 5) * 1000
    const deadline = Date.now() + (Number(start.expires_in) || 600) * 1000

    while (Date.now() < deadline) {
      await sleep(interval)
      try {
        const tok: any = await api.deviceToken(start.device_code)
        setToken(profile, tok.access_token)
        setProfile(profile, {
          base_url: base,
          dashboard_url: getProfile(profile).dashboard_url || DEFAULT_DASHBOARD_URL,
          org_id: tok.org?.id,
          org_name: tok.org?.name,
          email: tok.user?.email,
        })
        if (!this.jsonEnabled()) {
          this.log(`Signed in as ${tok.user?.email} (org: ${tok.org?.name}).`)
          this.log('Next: run `byte init` to add a provider key and create your Byte API key.')
        }
        return { status: 'signed_in', email: tok.user?.email, org: tok.org?.name, profile }
      } catch (err) {
        const code = err instanceof ByteError ? err.code : ''
        if (code === 'authorization_pending') continue
        if (code === 'slow_down') {
          interval += 5000
          continue
        }
        if (code === 'access_denied') return this.error('Authorization was denied in the dashboard.', { exit: 3 })
        if (code === 'expired_token') return this.error('The code expired. Run `byte login` again.', { exit: 3 })
        throw err
      }
    }
    return this.error('Login timed out. Run `byte login` again.', { exit: 3 })
  }
}
