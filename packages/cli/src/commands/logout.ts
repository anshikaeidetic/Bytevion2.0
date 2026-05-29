import { BaseCommand } from '../base'
import { clearCredentials, getToken } from '../lib/credentials'

export default class Logout extends BaseCommand {
  static description = 'Sign out of this terminal and revoke the stored session token.'

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Logout)
    const profile = this.profileFrom(flags)
    if (getToken(profile)) {
      try {
        await this.api(flags).cliLogout()
      } catch {
        // revoke is best effort; we always clear locally
      }
    }
    clearCredentials(profile)
    if (!this.jsonEnabled()) this.log(`Signed out of profile "${profile}".`)
    return { status: 'signed_out', profile }
  }
}
