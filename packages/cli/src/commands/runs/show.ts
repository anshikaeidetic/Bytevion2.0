import { Args } from '@oclif/core'

import { BaseCommand } from '../../base'
import * as ui from '../../lib/ui'
import { type RunBundle, type RunTurn, bundleHeaderLine, renderTurnsTable } from './index'

// `bytevion runs show <id>` - render one recorded run bundle's turns. The bundle is the gateway's
// turn-level recording for an agent session; this shows the ordered turns (each turn's model,
// finish reason, cost, latency, the tool calls it made, and whether the tool results were
// captured). Reuses the PURE turn renderer from runs/index.ts so the table tests with NO server.
// --json returns the raw bundle untouched.
export default class RunsShow extends BaseCommand {
  static description =
    'Render one recorded run bundle: its per-turn breakdown (model, finish reason, cost, latency, tool calls, and whether the tool results were captured for a pinned counterfactual replay).'

  static examples = [
    '<%= config.bin %> runs show 7f3a2b9c',
    '<%= config.bin %> runs show 7f3a2b9c --json',
    '<%= config.bin %> runs   # to find a bundle id',
  ]

  static args = {
    'bundle-id': Args.string({ description: 'Run bundle id (from `bytevion runs`)', required: true }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(RunsShow)
    await this.requireToken(flags)

    const bundle: RunBundle = (await this.api(flags).runDetail(args['bundle-id'])) as RunBundle
    // --json returns the raw bundle untouched so machine consumers get every field.
    if (this.jsonEnabled()) return bundle

    const turns: RunTurn[] = Array.isArray(bundle?.turns) ? bundle.turns : []
    this.log('')
    this.log(`  ${ui.theme.bold(bundleHeaderLine(bundle ?? ({} as RunBundle)))}`)
    this.log('')
    if (!turns.length) {
      this.log(`  ${ui.theme.muted('This bundle has no recorded turns.')}`)
      this.log('')
      return bundle
    }
    this.log(`  ${ui.theme.bold('Turns')} (Dep = the turn this one followed; Results = tool outputs captured for a pinned replay)`)
    this.log(renderTurnsTable(turns))
    this.log('')
    this.log(`  ${ui.theme.muted('Replay this bundle under another model with `bytevion run-diff ' + String(bundle?.bundle_id ?? '<id>') + ' --to-model <alias>`.')}`)
    this.log('')
    return bundle
  }
}
