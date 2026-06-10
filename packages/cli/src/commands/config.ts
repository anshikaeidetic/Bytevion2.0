import { BaseCommand } from '../base'
import { resolveActiveKeyContext } from '../lib/api'
import { formatProfileView, profileView } from '../lib/config'
import { getByteKey, getByteKeyPrefix } from '../lib/credentials'

export default class Config extends BaseCommand {
  static description = 'Show the full active profile: base URL, dashboard, org, email, active key, preset/mode.'

  static examples = ['<%= config.bin %> config', '<%= config.bin %> config --json']

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Config)
    await this.requireToken(flags)
    const profile = this.profileFrom(flags)
    // The full secret is preferred for the suffix; fall back to the stored 24-char prefix
    // when only that was kept (e.g. a key set via `keys use` without the secret).
    const keyOrPrefix = getByteKey(profile) ?? getByteKeyPrefix(profile)
    const dynamic = await resolveActiveKeyContext(this.api(flags), profile)
    // Show the base URL the HTTP client actually resolved (honoring --base-url / BYTE_BASE_URL),
    // not just the stored profile value, so `config` agrees with doctor/whoami (P1-02).
    const view = profileView(profile, keyOrPrefix, dynamic, { base_url: this.baseUrlFrom(flags) })
    if (!this.jsonEnabled()) this.log(formatProfileView(view))
    return view
  }
}
