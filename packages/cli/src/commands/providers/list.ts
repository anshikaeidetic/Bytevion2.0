import { BaseCommand } from '../../base'
import { renderTable } from '../../lib/output'

// Column headers shared by `providers list` and the connection table in `providers show`.
export const PROVIDER_COLUMNS = ['ID', 'Label', 'Status', 'Secret', 'Models']

// One table row for a provider connection. The backend reports the imported-model count as
// `models_fetched`; a missing count renders "-" and an explicit 0 renders 0 (not "-").
export function providerRow(c: any): Array<string | number | null | undefined> {
  return [c.id, c.label, c.status ?? '-', c.secret_last4 ? `****${c.secret_last4}` : '-', c.models_fetched ?? '-']
}

export default class ProvidersList extends BaseCommand {
  static description = 'List upstream provider connections for the current org.'

  async run(): Promise<unknown> {
    const { flags } = await this.parse(ProvidersList)
    this.requireToken(flags)
    const res: any = await this.api(flags).providersList()
    const rows: any[] = res.connections ?? res ?? []
    if (this.jsonEnabled()) return rows
    if (!rows.length) {
      this.log('No provider connections yet. Add one with `byte providers add`.')
      return rows
    }
    this.log(renderTable(PROVIDER_COLUMNS, rows.map((c) => providerRow(c))))
    return rows
  }
}
