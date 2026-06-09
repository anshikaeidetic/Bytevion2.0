import { Args } from '@oclif/core'

import { BaseCommand } from '../../base'
import * as ui from '../../lib/ui'

// The single honest NEVER-WORSE verdict line for `bytevion plan verify`. It is deliberately
// scoped to ONE observation of THIS task and makes NO DAG-level or statistical claim - the
// planner cannot prove per-node correctness, and a single run is not a significance test. Exactly
// this string is printed (on a never-worse verdict) and asserted in plan.test.ts so the wording
// can never silently drift into implying more than was measured.
export const PLAN_VERIFY_LINE = 'never-worse vs direct for this task (single observation)'

// The verdict line for a REGRESSION: a single observation where Byte was worse than direct on
// this task. Same single-observation scoping, opposite conclusion.
export const PLAN_VERIFY_REGRESSED_LINE = 'WORSE than direct for this task (single observation)'

// The verdict line when the server returned no usable dominance verdict for this task.
export const PLAN_VERIFY_UNKNOWN_LINE = 'no clear verdict for this task (single observation)'

// BV-004: the headline verdict is DRIVEN BY the real dominance_status, never hardcoded. Printing
// a fixed "never-worse" line beside a "dominance: regressed" detail was a direct self-
// contradiction that undermined the core never-worse promise. The never-worse tokens
// (dominant/dominated/neutral) are the ones the planner ships under; "regressed" is the explicit
// loss; anything else is an honest unknown. Returns { line, tone } so the command colours it
// without re-deriving the verdict.
export function verifyVerdict(dominance: string): { line: string; tone: 'ok' | 'bad' | 'muted' } {
  switch (String(dominance ?? '').toLowerCase()) {
    case 'dominant':
    case 'dominated':
    case 'neutral':
      return { line: PLAN_VERIFY_LINE, tone: 'ok' }
    case 'regressed':
      return { line: PLAN_VERIFY_REGRESSED_LINE, tone: 'bad' }
    default:
      return { line: PLAN_VERIFY_UNKNOWN_LINE, tone: 'muted' }
  }
}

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
    const dominance = String(res?.dominance_status ?? 'n/a')

    // --json returns the server verdict verbatim ({ dominance_status, note }) so a machine
    // consumer reads the structured result; the note is the backend's honestly-scoped string. A
    // regression still sets a nonzero exit code (without throwing, so the JSON is still emitted)
    // so a `plan verify --json | jq` gate fails on a worse-than-direct run. BV-004.
    if (this.jsonEnabled()) {
      if (verifyVerdict(dominance).tone === 'bad') process.exitCode = 4
      return res
    }

    // BV-004: the headline is DRIVEN by the real dominance_status, so it can never contradict the
    // dominance detail shown beneath it. A never-worse verdict reads green; a regression reads as
    // a loss (and exits nonzero so `plan verify` is a usable gate); an unknown verdict is neutral.
    const verdict = verifyVerdict(dominance)
    const colored =
      verdict.tone === 'ok' ? ui.theme.ok(verdict.line) : verdict.tone === 'bad' ? ui.theme.bad(verdict.line) : ui.theme.muted(verdict.line)
    this.log('')
    this.log(`  ${colored}`)
    this.log(`  ${ui.theme.muted(`dominance: ${dominance}`)}`)
    this.log('')
    // A regression exits nonzero so `plan verify` gates in CI (a worse-than-direct run fails).
    if (verdict.tone === 'bad') return this.exit(4)
    return res
  }
}
