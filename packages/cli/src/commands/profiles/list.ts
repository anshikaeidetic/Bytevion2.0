import { BaseCommand } from '../../base'
import { loadConfig, profileName } from '../../lib/config'
import { getByteKeyPrefix, getToken } from '../../lib/credentials'
import { renderTable } from '../../lib/output'

export default class ProfilesList extends BaseCommand {
  static description = 'List configured profiles and which one is active. Switch with `bytevion profiles use <name>`.'

  static aliases = ['profile list']

  static examples = ['<%= config.bin %> profiles list', '<%= config.bin %> profiles list --json']

  async run(): Promise<unknown> {
    const { flags } = await this.parse(ProfilesList)
    // Local-only: never requires a token, so it works before/after sign-in.
    const cfg = loadConfig()
    const active = profileName(flags.profile)
    const names = Object.keys(cfg.profiles ?? {})

    const rows = names.map((name) => {
      const p = cfg.profiles[name]
      return {
        profile: name,
        active: name === active,
        signed_in: Boolean(getToken(name)),
        key_suffix: getByteKeyPrefix(name)?.slice(-4),
        org: p?.org_name ?? undefined,
        base_url: p?.base_url ?? undefined,
      }
    })

    if (this.jsonEnabled()) return rows
    if (!rows.length) {
      this.log('No profiles configured. Run `bytevion login` to create the default profile.')
      return rows
    }
    this.log(
      renderTable(
        ['Active', 'Profile', 'Signed in', 'Key', 'Org', 'API'],
        rows.map((r) => [r.active ? '*' : '', r.profile, r.signed_in ? 'yes' : 'no', r.key_suffix ? `…${r.key_suffix}` : '-', r.org ?? '-', r.base_url ?? '-']),
      ),
    )
    return rows
  }
}
