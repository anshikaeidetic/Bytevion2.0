import { BaseCommand } from '../base'
import { getTokenExpiry } from '../lib/credentials'

// The explicit, allow-listed shape `whoami --json` projects. BV-028: the command used to
// spread the raw /auth/me payload verbatim, so any field the server later adds (internal
// flags, tokens, billing internals) would silently leak into a machine consumer's output.
// We pull out only the documented identity fields and the locally-derived session block, so
// the --json contract is stable and nothing unexpected ever rides along.
export interface WhoamiJson {
  user: { id?: number | string; email?: string; name?: string } | null
  org: { id?: number | string; name?: string; role?: string } | null
  profile: string
  base_url: string
  session?: { expires_at: number; days_remaining?: number }
}

// Project the documented user fields, or null when the server returned no user object.
function projectUser(user: any): WhoamiJson['user'] {
  if (!user || typeof user !== 'object') return null
  return { id: user.id, email: user.email, name: user.name }
}

// Project the documented org fields, or null when the server returned no org object.
function projectOrg(org: any): WhoamiJson['org'] {
  if (!org || typeof org !== 'object') return null
  return { id: org.id, name: org.name, role: org.role }
}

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

    // --json projects an explicit allow-list, never the raw /auth/me payload (BV-028), so a
    // future server-side field addition can never leak into a script's output.
    const out: WhoamiJson = {
      user: projectUser(me.user),
      org: projectOrg(me.org),
      profile,
      base_url: this.baseUrlFrom(flags),
      session: expiry !== undefined ? { expires_at: expiry, days_remaining: days } : undefined,
    }
    return out
  }
}
