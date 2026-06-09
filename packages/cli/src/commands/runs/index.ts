import { Flags } from '@oclif/core'

import { BaseCommand } from '../../base'
import { fmtUsd, renderTable } from '../../lib/output'
import * as ui from '../../lib/ui'

// `bytevion runs` - list the recorded run bundles for the org. A run bundle is the turn-level
// tool-I/O recording the gateway captures for an agent session: each turn's selected model,
// finish reason, cost, latency, the tool calls it made, and whether the tool RESULTS were
// captured (so a counterfactual `run-diff` can pin them). Recording is server-side and ON by
// default; this is purely a read surface over what the gateway already has.
//
// As with `prove` / `plan`, the rendering is a set of PURE, exported functions over the bundle
// shape the BACKEND emits, so the table tests with NO server (see runs.test.ts); the command only
// wires the api client to feed them. `runs show <id>` (runs/show.ts) reuses the turn renderer.
// --json returns the raw list untouched.

// --- run-bundle types (the backend is authoritative; the CLI renders, it does not compute) ---

// One tool call a turn made. Only the name is part of the rendered contract; an args/id payload
// may ride along but the list/show views key on `name` (the tool-call SEQUENCE is the signal).
export interface RunToolCall {
  name?: string
}

// One recorded turn of a run. `depends_on` is the DAG edge: the turn(s) this one followed. The
// backend emits it as EITHER a scalar index (a single parent), an ARRAY of indices/ids (a
// multi-parent / fan-in turn, e.g. [] or ['n0']), or null/undefined for a root turn. The renderer
// must handle all three (BV-060): String([]) is '' which used to show a blank Dep column.
export type DependsOn = number | string | Array<number | string> | null | undefined

export interface RunTurn {
  turn_index: number
  depends_on?: DependsOn
  selected_alias?: string
  finish_reason?: string
  cost_usd?: number
  latency_ms?: number
  tool_calls?: RunToolCall[]
  has_tool_results?: boolean
}

// Render the `depends_on` DAG edge for the Dep column, handling every shape the backend emits
// (BV-060): null/undefined -> '-'; an empty array -> '-' (a root turn, NOT a blank cell); a
// populated array -> its members joined by ','; a scalar -> its string form. Exported so the
// scalar/null/array contract is unit-testable.
export function formatDependsOn(dep: DependsOn): string {
  if (dep === null || dep === undefined) return '-'
  if (Array.isArray(dep)) {
    const parts = dep.map((d) => String(d).trim()).filter(Boolean)
    return parts.length ? parts.join(',') : '-'
  }
  const s = String(dep).trim()
  return s || '-'
}

// A recorded run bundle. `turn_count` + `total_cost_usd` are the server's own rollups (the CLI
// shows them as-is rather than re-summing, so the list and the detail always agree). `label` is
// the optional session label a `bytevion record --label <name>` run stamped on its turns.
export interface RunBundle {
  bundle_id: string
  session_id?: string
  label?: string | null
  created_at?: string
  turn_count?: number
  total_cost_usd?: number
  turns?: RunTurn[]
}

// --- coercion / formatting helpers (defensive: a sparse bundle must render cleanly, never NaN) ---

const num = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) ? v : Number(v) || 0)

// A short, stable id head for a table cell so a long bundle/session id never blows out the column;
// the full id is always available via --json and is what `runs show <id>` / `run-diff <id>` take.
export function shortId(value: unknown, n = 16): string {
  const s = typeof value === 'string' ? value : String(value ?? '')
  if (!s) return '-'
  return s.length > n ? `${s.slice(0, n)}…` : s
}

// "2026-06-09T14:00:00Z" -> "2026-06-09 14:00"; a bare date passes through; junk folds to a dash so
// a malformed timestamp is visibly missing rather than rendered as a confident value.
export function fmtCreated(value: unknown): string {
  if (typeof value !== 'string' || !value) return '-'
  const m = value.match(/^(\d{4}-\d{2}-\d{2})(?:[T ](\d{2}:\d{2}))?/)
  if (!m) return value
  return m[2] ? `${m[1]} ${m[2]}` : m[1]
}

// The label cell: an empty/absent label reads as a muted "(unlabeled)" rather than a blank so the
// column never looks broken. The raw label is preserved for --json.
export function labelCell(value: unknown): string {
  const s = typeof value === 'string' ? value.trim() : ''
  return s || '(unlabeled)'
}

// Normalize whatever the list endpoint returns (a bare array, or { runs: [...] } / { bundles: [...] })
// to an array of bundles, so the renderer never has to care about the envelope shape.
export function asBundleList(payload: unknown): RunBundle[] {
  if (Array.isArray(payload)) return payload as RunBundle[]
  if (payload && typeof payload === 'object') {
    const o = payload as Record<string, unknown>
    for (const key of ['runs', 'bundles', 'items', 'data']) {
      if (Array.isArray(o[key])) return o[key] as RunBundle[]
    }
  }
  return []
}

// --- pure renderers: each returns the string to print, so they test without a server ---

// The list table: one row per recorded bundle with its id, label, turn count, total cost, and
// when it was recorded. renderTable falls back to TSV when piped (NO_COLOR / non-TTY).
export function renderRunsTable(bundles: RunBundle[]): string {
  const rows = bundles.map((b) => [
    shortId(b.bundle_id),
    labelCell(b.label),
    String(Math.round(num(b.turn_count))),
    fmtUsd(num(b.total_cost_usd)),
    fmtCreated(b.created_at),
  ])
  return renderTable(['Bundle', 'Label', 'Turns', 'Cost', 'Created'], rows)
}

// The per-turn table for a single bundle (shared with `runs show`): each turn's index + the turn
// it depended on (the DAG edge), the model it routed to, its finish reason, cost, latency, the
// tool calls it made (by name; the SEQUENCE is the signal run-diff diffs), and whether the tool
// results were captured (so a pinned counterfactual replay is possible).
export function renderTurnsTable(turns: RunTurn[]): string {
  const rows = turns.map((t) => {
    const calls = Array.isArray(t.tool_calls) ? t.tool_calls : []
    const names = calls.map((c) => String(c?.name ?? '').trim()).filter(Boolean)
    // BV-060: depends_on may be a scalar, an array (incl. []), or null; formatDependsOn renders all
    // three (an empty array reads as '-' rather than a blank Dep cell).
    const dep = formatDependsOn(t.depends_on)
    return [
      String(num(t.turn_index)),
      dep,
      String(t.selected_alias ?? '-'),
      String(t.finish_reason ?? '-'),
      fmtUsd(num(t.cost_usd)),
      `${Math.round(num(t.latency_ms)).toLocaleString('en-US')}ms`,
      names.length ? names.join(', ') : '-',
      t.has_tool_results ? 'yes' : 'no',
    ]
  })
  return renderTable(
    ['Turn', 'Dep', 'Model', 'Finish', 'Cost', 'Latency', 'Tools', 'Results'],
    rows,
  )
}

// The one-line header for a single bundle (shared with `runs show`): the id, the label, the turn
// count, and the total cost, so a reader sees the rollup before the per-turn table. Pulled into a
// pure function so the header text is testable.
export function bundleHeaderLine(b: RunBundle): string {
  const turns = Math.round(num(b.turn_count) || (Array.isArray(b.turns) ? b.turns.length : 0))
  return `bundle ${shortId(b.bundle_id, 24)} · label ${labelCell(b.label)} · ${turns} turn(s) · ${fmtUsd(num(b.total_cost_usd))}`
}

export default class Runs extends BaseCommand {
  static description =
    'List the recorded run bundles for your org. A run bundle is the turn-level recording the gateway captures for an agent session (recording is on by default): each turn\'s model, cost, latency, tool calls, and whether the tool results were captured. Use `runs show <id>` to see a bundle\'s turns, and `run-diff <id>` to replay it under a different model/preset.'

  static examples = [
    '<%= config.bin %> runs',
    '<%= config.bin %> runs --label nightly-eval',
    '<%= config.bin %> runs --limit 50 --json',
    '<%= config.bin %> runs show 7f3a…   # the turns of one bundle',
  ]

  static flags = {
    label: Flags.string({ description: 'Only list bundles recorded under this session label (set by `bytevion record --label`).' }),
    limit: Flags.integer({ description: 'Cap the number of bundles listed (the server applies its own default otherwise).' }),
  }

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Runs)
    await this.requireToken(flags)

    const payload: any = await this.api(flags).runsList({ label: flags.label, limit: flags.limit })
    // --json returns the raw list untouched so machine consumers get every field.
    if (this.jsonEnabled()) return payload

    const bundles = asBundleList(payload)
    this.log('')
    if (!bundles.length) {
      this.log(
        `  ${ui.theme.muted('No recorded runs yet. Recording is on by default - run an agent through the Byte gateway (or `bytevion record -- <agent command>`) and the turns land here.')}`,
      )
      this.log('')
      return payload
    }

    this.log(`  ${ui.theme.bold('Recorded runs')}${flags.label ? ui.theme.muted(`  ·  label ${flags.label}`) : ''}`)
    this.log(renderRunsTable(bundles))
    this.log('')
    this.log(`  ${ui.theme.muted('Inspect a bundle with `bytevion runs show <id>`; replay it under another model with `bytevion run-diff <id> --to-model <alias>`.')}`)
    this.log('')
    return payload
  }
}
