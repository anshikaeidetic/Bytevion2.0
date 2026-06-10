import { BaseCommand } from '../../base'

// Column headers shared by `providers list` and the connection table in `providers show`.
export const PROVIDER_COLUMNS = ['ID', 'Label', 'Status', 'Secret', 'Models']

// One table row for a provider connection. The backend reports the imported-model count as
// `models_fetched`; a missing count renders "-" and an explicit 0 renders 0 (not "-").
export function providerRow(c: any): Array<string | number | null | undefined> {
  return [c.id, c.label, c.status ?? '-', c.secret_last4 ? `****${c.secret_last4}` : '-', c.models_fetched ?? '-']
}

// `providers list` columns with the alias surfaced. Kept separate from PROVIDER_COLUMNS so
// `providers show` and the existing row contract stay unchanged.
export const PROVIDER_COLUMNS_WITH_ALIAS = ['ID', 'Label', 'Status', 'Secret', 'Models', 'Alias']

// Summarise a connection's aliases for the list row: the single alias when there is one,
// "<alias> (+N)" when there are several (primary first), and "-" when none are imported.
export function aliasSummary(aliases: string[]): string {
  if (!aliases.length) return '-'
  if (aliases.length === 1) return aliases[0]
  return `${aliases[0]} (+${aliases.length - 1})`
}

// Row for a connection plus its alias summary. Reuses providerRow so the first five cells
// stay identical to `providers show` and the original contract.
export function providerRowWithAlias(c: any, aliases: string[]): Array<string | number | null | undefined> {
  return [...providerRow(c), aliasSummary(aliases)]
}

export default class ProvidersList extends BaseCommand {
  static description = 'List upstream provider connections for the current org, with each connection\'s byte alias.'

  async run(): Promise<unknown> {
    const { flags } = await this.parse(ProvidersList)
    await this.requireToken(flags)
    const api = this.api(flags)
    const res: any = await api.providersList()
    const rows: any[] = res.connections ?? res ?? []
    // Map each connection to its imported aliases (primary first). Best-effort: if the
    // models fetch fails, every row falls back to "-" and the table still renders. Fetched
    // only when the table will actually render (runList's json/empty paths return first),
    // so --json and an empty org never pay the extra models call.
    const aliasesByConn = this.jsonEnabled() || !rows.length ? new Map<number, string[]>() : await this.aliasMap(api)
    return this.runList(rows, {
      empty: 'No provider connections yet. Add one with `bytevion providers add`.',
      head: PROVIDER_COLUMNS_WITH_ALIAS,
      row: (c) => providerRowWithAlias(c, aliasesByConn.get(c.id) ?? []),
    })
  }

  // Build connection_id -> [alias, ...] from the models listing. Enabled models sort first
  // so the "primary" alias shown is one the gateway can actually route to.
  private async aliasMap(api: ReturnType<ProvidersList['api']>): Promise<Map<number, string[]>> {
    const map = new Map<number, string[]>()
    try {
      const res: any = await api.modelsList()
      const models: any[] = Array.isArray(res) ? res : res?.models ?? []
      const sorted = [...models].sort((a, b) => Number(Boolean(b?.enabled)) - Number(Boolean(a?.enabled)))
      for (const m of sorted) {
        const cid = m?.connection_id
        const alias = m?.byte_alias
        if (typeof cid !== 'number' || !alias) continue
        const list = map.get(cid) ?? []
        list.push(String(alias))
        map.set(cid, list)
      }
    } catch {
      // leave the map empty; rows render "-"
    }
    return map
  }
}
