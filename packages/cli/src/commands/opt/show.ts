import pc from 'picocolors'

import { BaseCommand } from '../../base'
import { optimizationDescription, presetCard } from '../../lib/presets'

export default class OptShow extends BaseCommand {
  static description = 'Show the current optimization mode and every layer running on your requests.'

  async run(): Promise<unknown> {
    const { flags } = await this.parse(OptShow)
    await this.requireToken(flags)
    const res: any = await this.api(flags).optShow()
    if (this.jsonEnabled()) return res

    const settings = res.settings ?? res
    const mode = settings.default_mode ?? '-'
    const card = presetCard(mode)

    this.log('')
    this.log(`  ${pc.bold('Optimization mode')}  ${pc.cyan(mode)}${card ? pc.dim(`  ${card.hint}`) : ''}`)
    this.log(`  ${pc.bold('Cache mode')}         ${pc.cyan(settings.cache_mode ?? '-')}`)

    const layers: any[] = Array.isArray(res.layers) ? res.layers : []
    if (layers.length) {
      const on = layers.filter((l) => l.enabled).length
      this.log(`  ${pc.bold('Active layers')}      ${pc.green(String(on))}${pc.dim(`/${layers.length}`)} running on every request`)
      this.log('')
      for (const l of layers) {
        const name = String(l.title ?? l.plain_label ?? l.key ?? 'layer')
        const desc = optimizationDescription(l.key) ?? (typeof l.plain_label === 'string' ? l.plain_label : undefined)
        this.log(l.enabled ? `  ${pc.green('●')} ${name}` : `  ${pc.dim('○')} ${pc.dim(name)}`)
        if (desc) this.log(`      ${pc.dim(desc)}`)
      }
    }
    this.log('')
    this.log(pc.dim('  Run with --json for the full settings object.'))
    return res
  }
}
