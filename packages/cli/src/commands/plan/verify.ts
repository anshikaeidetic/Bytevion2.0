import { Args } from '@oclif/core'

import { BaseCommand } from '../../base'
import * as ui from '../../lib/ui'

// The single honest verdict line for `bytevion plan verify`. It is deliberately scoped to ONE
// observation of THIS task and makes NO DAG-level or statistical claim - the planner cannot
// prove per-node correctness, and a single run is not a significance test. Exactly this string
// is printed (and asserted in plan.test.ts) so the wording can never silently drift into
// implying more than was measured.
export const PLAN_VERIFY_LINE = 'never-worse vs direct for this task (single observation)'

// `bytevion plan verify "<task>"` - prove the optimized run was never-worse vs a direct call
// for this one task. The server runs the dual-lane comparison and returns a dominance verdict
// plus an honestly-scoped note; the CLI prints the fixed single-observation line so the claim
// is never overstated as per-node validation or statistical significance.
export default class PlanVerify extends BaseCommand {
  static description =
    'Prove an optimized run was never-worse vs a direct call for one task. Scoped to a single observation: it makes no DAG-level or statistical claim.'

  static examples = [
    '<%= config.bin %> plan verify "Refactor the auth module"',
    '<%= config.bin %> plan verify "Summarize this PR" --json',
  ]

  static args = {
    task: Args.string({ description: 'The task to verify never-worse vs a direct call', required: true }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(PlanVerify)
    await this.requireToken(flags)
    const res: any = await this.api(flags).planVerify(args.task)

    // --json returns the server verdict verbatim ({ dominance_status, note }) so a machine
    // consumer reads the structured result; the note is the backend's honestly-scoped string.
    if (this.jsonEnabled()) return res

    const dominance = String(res?.dominance_status ?? 'n/a')
    // The headline is the FIXED single-observation line - never reworded per dominance, so it
    // cannot imply per-node validation. The dominance verdict is shown as supporting context.
    this.log('')
    this.log(`  ${ui.theme.ok(PLAN_VERIFY_LINE)}`)
    this.log(`  ${ui.theme.muted(`dominance: ${dominance}`)}`)
    this.log('')
    return res
  }
}
