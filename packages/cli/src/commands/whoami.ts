import { BaseCommand } from '../base'
import { getTokenExpiry } from '../lib/credentials'

export default class Whoami extends BaseCommand {
  static description = 'Show the signed-in identity for the current profile.'

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Whoami)
    await this.requireToken(flags)
    const profile = this.profileFrom(flags)
    const me: any = await this.api(flags).me()

    const expiry = getTokenExpiry(profile)
    const days = expiry !== undefined ? Math.ceil((expiry - Date.now()) / (24 * 60 * 60 * 1000)) : undefined

    if (!this.jsonEnabled()) {
      this.log(`Email:   ${me.user?.email ?? '-'}`)
      this.log(`Org:     ${me.org?.name ?? '-'} (id ${me.org?.id ?? '-'})`)
      this.log(`Profile: ${profile}`)
      this.log(`API:     ${this.baseUrlFrom(flags)}`)
      if (days !== undefined) {
        this.log(`Session: ${days > 0 ? `expires in ${days} day(s)` : 'expired, run `bytevion login --renew`'}`)
      }
    }
    return { ...me, session: expiry !== undefined ? { expires_at: expiry, days_remaining: days } : undefined }
  }
}
