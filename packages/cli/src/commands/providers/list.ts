import { BaseCommand } from '../../base'
import { renderTable } from '../../lib/output'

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
    this.log(
      renderTable(
        ['ID', 'Label', 'Status', 'Secret', 'Models'],
        rows.map((c) => [c.id, c.label, c.status ?? '-', c.secret_last4 ? `****${c.secret_last4}` : '-', c.model_count ?? c.models ?? '-']),
      ),
    )
    return rows
  }
}
