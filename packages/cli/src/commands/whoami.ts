import { BaseCommand } from '../base'

export default class Whoami extends BaseCommand {
  static description = 'Show the signed-in identity for the current profile.'

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Whoami)
    this.requireToken(flags)
    const me: any = await this.api(flags).me()
    if (!this.jsonEnabled()) {
      this.log(`Email:   ${me.user?.email ?? '-'}`)
      this.log(`Org:     ${me.org?.name ?? '-'} (id ${me.org?.id ?? '-'})`)
      this.log(`Profile: ${this.profileFrom(flags)}`)
      this.log(`API:     ${this.baseUrlFrom(flags)}`)
    }
    return me
  }
}
