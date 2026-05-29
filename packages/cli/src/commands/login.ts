import { Flags } from '@oclif/core'

import { BaseCommand } from '../base'
import { deviceLogin } from '../lib/auth'
import * as ui from '../lib/ui'

export default class Login extends BaseCommand {
  static description = 'Sign in from this terminal by approving a device code in the dashboard.'

  static examples = ['<%= config.bin %> login', '<%= config.bin %> login --no-browser']

  static flags = {
    'no-browser': Flags.boolean({ description: 'Do not open the browser automatically' }),
  }

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Login)
    const profile = this.profileFrom(flags)
    const base = this.baseUrlFrom(flags)
    const res = await deviceLogin({ baseUrl: base, profile, noBrowser: flags['no-browser'] })
    if (!this.jsonEnabled()) {
      await ui.log.success(`Signed in as ${res.email} (org: ${res.org}). Next: byte setup`)
    }
    return { status: 'signed_in', email: res.email, org: res.org, profile }
  }
}
