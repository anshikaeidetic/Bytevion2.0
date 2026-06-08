import { spawn } from 'node:child_process'
import { randomUUID } from 'node:crypto'

import { Flags } from '@oclif/core'

import { BaseCommand } from '../../base'
import { ByteError } from '../../lib/errors'
import { fmtUsd } from '../../lib/output'
import { sleep } from '../../lib/util'
import * as ui from '../../lib/ui'
import { type RunBundle, asBundleList, labelCell, shortId } from '../runs/index'

// `bytevion record [--label <name>] -- <agent command>` - run an agent command that is already
// wired to the Byte gateway, under a session LABEL, then surface the run bundle its turns landed
// in (the bundle_id + a summary: turn count, total cost).
//
// HONESTY: recording is server-side and ON by default. This command does NOT record anything
// itself - the gateway already captures every turn. What it adds is (1) a session label, exported
// to the child via BYTE_RUN_LABEL so the gateway tags the produced bundle, and (2) surfacing the
// resulting bundle by polling `GET /api/v1/runs` for the newest bundle carrying that label, so the
// user does not have to hunt for it in `bytevion runs`. The label is the join key (never a
// race-prone time window): the bundle is matched by label, falling back to "newest since we
// started" only when the server did not echo the label back.
//
// Everything after `--` is the verbatim agent command + its args. It inherits this process's
// stdio so the agent runs exactly as it would on its own; record adds only the label env and the
// post-run summary. The child's exit code is propagated so `record` is transparent in a script.

// The env var the child agent forwards to the gateway to label its session's bundle. A second,
// widely-recognized alias is set too so a harness that reads either name picks it up; both carry
// the same value so there is never an ambiguous label.
export const RUN_LABEL_ENV = 'BYTE_RUN_LABEL'
export const SESSION_LABEL_ENV = 'BYTE_SESSION_LABEL'

// How long to wait for the freshly-recorded bundle to show up after the agent exits, and how often
// to poll. Recording is written as the gateway finalizes each turn, so the bundle is usually
// present immediately; the short poll covers a small write-visibility lag without hanging a script.
const POLL_TIMEOUT_MS = 8_000
const POLL_INTERVAL_MS = 750

// A run "session" id minted per `record` invocation. It is exported alongside the label so a
// future server can correlate the bundle to this exact run even if two runs share a label; the
// label remains the primary, user-facing join key.
function newRunSessionId(): string {
  return `rec-${randomUUID()}`
}

// Pick the bundle this record run produced from a freshly-fetched list. Prefer an exact label
// match (the gateway echoed our label back) and, among those, the newest by created_at. When no
// row carries the label (older server, or label not echoed), fall back to the newest bundle
// created at/after we started - never a blind "first row", so a pre-existing bundle is not
// mis-claimed. Exported so the selection logic tests with NO server.
export function pickRecordedBundle(
  bundles: RunBundle[],
  opts: { label?: string; startedAtMs: number },
): RunBundle | undefined {
  const list = Array.isArray(bundles) ? bundles : []
  if (!list.length) return undefined

  const createdMs = (b: RunBundle): number => {
    const t = typeof b.created_at === 'string' ? Date.parse(b.created_at) : NaN
    return Number.isNaN(t) ? 0 : t
  }
  const newest = (a: RunBundle, b: RunBundle): RunBundle => (createdMs(b) >= createdMs(a) ? b : a)

  if (opts.label) {
    const labeled = list.filter((b) => typeof b.label === 'string' && b.label.trim() === opts.label)
    if (labeled.length) return labeled.reduce(newest)
  }

  // No label match: only claim a bundle created since this run began, so a stale bundle from a
  // prior session is never reported as the one we just recorded. A small negative skew tolerance
  // absorbs clock differences between the CLI host and the server.
  const SKEW_MS = 5_000
  const fresh = list.filter((b) => createdMs(b) >= opts.startedAtMs - SKEW_MS)
  if (fresh.length) return fresh.reduce(newest)
  return undefined
}

export default class RecordCommand extends BaseCommand {
  static strict = false

  static description =
    'Run an agent command (already wired to the Byte gateway) under a session label, then surface the run bundle its turns were recorded into. Recording is server-side and on by default; this scopes the run with a label and prints the produced bundle id + a summary (turns, total cost). Everything after `--` is the agent command to run.'

  static examples = [
    '<%= config.bin %> record --label nightly-eval -- my-agent --task "fix the failing test"',
    '<%= config.bin %> record -- claude -p "summarize the repo"',
    '<%= config.bin %> record --label demo --json -- my-agent run',
  ]

  static flags = {
    label: Flags.string({ description: 'Session label to tag this run\'s bundle with (so `bytevion runs --label <name>` finds it).' }),
  }

  async run(): Promise<unknown> {
    const { argv, flags } = await this.parse(RecordCommand)
    await this.requireToken(flags)

    // Everything after the oclif flags is the agent command + its args. oclif strips a leading
    // `--`, so argv is exactly [command, ...args]. An empty argv is a usage error.
    const parts = (argv as string[]).filter((a) => typeof a === 'string')
    if (!parts.length) {
      this.error('Provide the agent command to run after `--`, e.g. `bytevion record --label demo -- my-agent run`.', {
        code: 'BYTE_USAGE',
        exit: 2,
      })
    }
    const [command, ...commandArgs] = parts

    // A label is the join key used to find the produced bundle. Default to a generated one so a
    // user who omits --label still gets a precise match (rather than the time-window fallback).
    const label = (flags.label && flags.label.trim()) || `record-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, '')}`
    const runSessionId = newRunSessionId()
    const startedAtMs = Date.now()

    if (!this.jsonEnabled()) {
      this.logToStderr('')
      this.logToStderr(`  ${ui.theme.bold('Recording')} ${ui.theme.accent(command)} under label ${ui.theme.accent(label)}`)
      this.logToStderr(`  ${ui.theme.muted('Recording is server-side and on by default; this labels the run and surfaces the bundle when it exits.')}`)
      this.logToStderr('')
    }

    // Run the agent with the label exported, inheriting stdio so it behaves exactly as on its own.
    const exitCode = await this.runAgent(command, commandArgs, { label, runSessionId })

    // Find the bundle the run produced. A non-zero agent exit is still recorded (the turns up to
    // the failure landed), so we surface the bundle regardless, then propagate the agent's exit
    // code so `record` stays transparent in a script.
    const bundle = await this.findBundle(flags, { label, startedAtMs })

    if (this.jsonEnabled()) {
      // Machine output: the agent's exit code, the label, and the produced bundle summary (null
      // when none was found in the poll window).
      return {
        label,
        run_session_id: runSessionId,
        agent_exit_code: exitCode,
        bundle: bundle ? this.bundleSummary(bundle) : null,
      }
    }

    this.renderSummary(bundle, { label, exitCode })
    // Mirror the agent's exit code so a failing agent fails `record` too (but the summary above
    // still printed). A zero exit returns the bundle for any programmatic caller.
    if (exitCode !== 0) return this.exit(exitCode)
    return bundle ?? null
  }

  // Spawn the agent command with the label/session exported, inheriting this process's stdio so the
  // agent's own prompts and output pass straight through. Resolves the child's exit code (a signal
  // termination maps to 1 so the caller still sees a failure). Never throws on a normal non-zero
  // exit; only a spawn FAILURE (e.g. command not found) is surfaced as a coded error.
  private runAgent(
    command: string,
    args: string[],
    ctx: { label: string; runSessionId: string },
  ): Promise<number> {
    const env = {
      ...process.env,
      [RUN_LABEL_ENV]: ctx.label,
      [SESSION_LABEL_ENV]: ctx.label,
      // A correlation id for the run, exported under a stable name a future harness can forward.
      BYTE_RUN_SESSION_ID: ctx.runSessionId,
    }
    return new Promise<number>((resolve, reject) => {
      let settled = false
      const finish = (fn: () => void): void => {
        if (settled) return
        settled = true
        fn()
      }
      try {
        const child = spawn(command, args, { stdio: 'inherit', env, windowsHide: true, shell: false })
        child.once('error', (err: NodeJS.ErrnoException) => {
          // ENOENT = the command does not exist on PATH: a precise, actionable usage failure.
          if (err?.code === 'ENOENT') {
            finish(() =>
              reject(new ByteError(`Cannot run "${command}": command not found on PATH.`, 'BYTE_RECORD_SPAWN', 2)),
            )
          } else {
            finish(() => reject(new ByteError(`Failed to run "${command}": ${err?.message ?? 'spawn error'}`, 'BYTE_RECORD_SPAWN', 2)))
          }
        })
        child.once('exit', (code, signal) => {
          // A clean numeric exit is propagated as-is; a signal kill (code null) maps to 1 so the
          // caller still sees a non-success result.
          finish(() => resolve(typeof code === 'number' ? code : signal ? 1 : 0))
        })
      } catch (err) {
        finish(() => reject(new ByteError(`Failed to run "${command}": ${(err as Error)?.message ?? 'spawn error'}`, 'BYTE_RECORD_SPAWN', 2)))
      }
    })
  }

  // Poll the runs list for the bundle this run produced, matched by label (with a created-since
  // fallback). Best-effort: a transient list failure or an empty poll window resolves to undefined
  // so `record` still propagates the agent's exit code instead of erroring on the summary step.
  private async findBundle(flags: Record<string, any>, ctx: { label: string; startedAtMs: number }): Promise<RunBundle | undefined> {
    const api = this.api(flags)
    const spin = !this.jsonEnabled() ? await ui.spinner() : null
    spin?.start('Finding the recorded bundle…')
    try {
      const deadline = Date.now() + POLL_TIMEOUT_MS
      for (;;) {
        let bundle: RunBundle | undefined
        try {
          const payload: any = await api.runsList({ label: ctx.label })
          bundle = pickRecordedBundle(asBundleList(payload), ctx)
        } catch {
          // A list error mid-poll is non-fatal; try again until the deadline.
          bundle = undefined
        }
        if (bundle) return bundle
        if (Date.now() >= deadline) return undefined
        await sleep(POLL_INTERVAL_MS)
      }
    } finally {
      spin?.stop('Done')
    }
  }

  // The machine-readable summary of a produced bundle: id, label, turns, and total cost.
  private bundleSummary(b: RunBundle): Record<string, unknown> {
    const turns = typeof b.turn_count === 'number' ? b.turn_count : Array.isArray(b.turns) ? b.turns.length : 0
    return {
      bundle_id: b.bundle_id,
      label: typeof b.label === 'string' ? b.label : null,
      turn_count: turns,
      total_cost_usd: typeof b.total_cost_usd === 'number' ? b.total_cost_usd : 0,
    }
  }

  // The human summary: the produced bundle id + a one-line rollup (turns, total cost) and the
  // command to inspect it. When no bundle was found in the poll window, say so honestly with the
  // label to look under, rather than implying nothing was recorded.
  private renderSummary(bundle: RunBundle | undefined, ctx: { label: string; exitCode: number }): void {
    this.log('')
    if (!bundle) {
      this.log(`  ${ui.theme.warn('No recorded bundle surfaced yet.')} ${ui.theme.muted(`It may still be finalizing - check \`bytevion runs --label ${ctx.label}\` in a moment.`)}`)
      this.log('')
      return
    }
    const turns = typeof bundle.turn_count === 'number' ? bundle.turn_count : Array.isArray(bundle.turns) ? bundle.turns.length : 0
    const cost = typeof bundle.total_cost_usd === 'number' ? bundle.total_cost_usd : 0
    this.log(`  ${ui.theme.ok('Recorded')} bundle ${ui.theme.accent(shortId(bundle.bundle_id, 24))} · label ${labelCell(bundle.label)}`)
    this.log(`  ${turns} turn(s) · ${fmtUsd(cost)}`)
    this.log(`  ${ui.theme.muted(`Inspect with \`bytevion runs show ${bundle.bundle_id}\`; replay with \`bytevion run-diff ${bundle.bundle_id} --to-model <alias>\`.`)}`)
    this.log('')
  }
}
