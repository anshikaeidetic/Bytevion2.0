import { BaseCommand } from '../../base'

export default class OptShow extends BaseCommand {
  static description = 'Show the current optimization preset and layer states for the org.'

  async run(): Promise<unknown> {
    const { flags } = await this.parse(OptShow)
    this.requireToken(flags)
    const res: any = await this.api(flags).optShow()
    if (this.jsonEnabled()) return res
    const settings = res.settings ?? res
    this.log(`Preset (default_mode): ${settings.default_mode ?? '-'}`)
    this.log(`Cache mode:            ${settings.cache_mode ?? '-'}`)
    const layers: any[] = Array.isArray(res.layers) ? res.layers : []
    if (layers.length) {
      const enabled = layers.filter((l) => l.enabled).length
      this.log(`Layers enabled:        ${enabled}/${layers.length}`)
    }
    this.log('Run with --json for the full settings object.')
    return res
  }
}
