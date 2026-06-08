import { BaseCommand } from '../../base'
import { getByteKeyPrefix } from '../../lib/credentials'
import { renderTable } from '../../lib/output'

// Last 4 chars of a key's prefix. The control plane returns only `key_prefix` (the
// `byte_sk_live_` boilerplate + a slice of the random tail), never the full secret, so
// the last 4 of that prefix are the most distinguishing non-secret identifier we can show.
function suffixOf(keyPrefix: unknown): string {
  const s = typeof keyPrefix === 'string' ? keyPrefix : ''
  return s ? s.slice(-4) : '-'
}

export default class KeysList extends BaseCommand {
  static description = 'List the Byte API keys for the current org. The active key is marked Primary.'

  async run(): Promise<unknown> {
    const { flags } = await this.parse(KeysList)
    await this.requireToken(flags)
    const api = this.api(flags)
    const rows: any[] = await api.keysList()
    if (this.jsonEnabled()) return rows
    if (!rows.length) {
      this.log('No keys yet. Create one with `bytevion keys create <name>`.')
      return rows
    }
    // The active key for this terminal session, identified by its 24-char prefix so a row
    // can be flagged Primary without the CLI ever holding the full secret.
    const activePrefix = getByteKeyPrefix(this.profileFrom(flags))
    this.log(
      renderTable(
        ['ID', 'Name', 'Suffix', 'Preset', 'Active', 'Primary', 'Last used'],
        rows.map((k) => [
          k.id,
          k.name,
          suffixOf(k.key_prefix),
          k.preset ?? '-',
          k.active ? 'yes' : 'no',
          activePrefix && k.key_prefix === activePrefix ? '*' : '',
          k.last_used_at ?? '-',
        ]),
      ),
    )
    // Keys are org-scoped, not model-scoped: there is no per-key model count. Surface the
    // org's connected-model count once, and point at `providers show` for alias -> model.
    const connected = await this.connectedModelCount(api)
    if (connected !== undefined) {
      this.log('')
      this.log(`Connected models in this org: ${connected}. Run \`bytevion providers show <id>\` for alias -> model.`)
    }
    return rows
  }

  // Best-effort count of enabled (connected) models for the org. Any fetch failure returns
  // undefined so the keys table still renders; the count line is simply omitted.
  private async connectedModelCount(api: ReturnType<KeysList['api']>): Promise<number | undefined> {
    try {
      const res: any = await api.modelsList()
      const models: any[] = Array.isArray(res) ? res : res?.models ?? []
      return models.filter((m) => m?.enabled).length
    } catch {
      return undefined
    }
  }
}
