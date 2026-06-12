import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { basename, join } from 'node:path'

import { fmtUsd, num } from './output'
import { byteDir } from './paths'

// A `bytevion compare --suite <file>` run: load a prompt set, run direct-vs-Byte on each, and
// flag any prompt whose dominance regresses or whose accuracy lift drops versus a saved
// baseline. Baselines persist under ~/.byte/compare-baselines/ so the first run records the
// bar and later runs gate against it (`--json` makes this CI-friendly).
//
// Everything here is pure I/O + comparison logic with the network injected as `runner`, so
// the diff math is unit-testable without a server.

// How far accuracy lift may fall below baseline before it counts as a regression. Small
// noise around the same value should not flag; a real drop should.
const ACCURACY_EPSILON = 0.005

// Dominance ranked best→worst across the FULL gateway vocabulary (C5/C6). A drop in rank
// (e.g. dominant → partial, partial → neutral) is a regression.
//
// C6: "partial" (Byte won on one axis, not a clean sweep) sits BETWEEN the full wins and
// neutral. The old table did not know the token, so it folded to the unmeasured rank (1):
// a baseline partial degrading to a measured neutral passed SILENTLY (1 → 2 read as an
// improvement) and a neutral improving to partial FALSE-FLAGGED (2 → 1). "failed" (a lane
// errored — the pair was never actually compared) ranks WITH regressed at the bottom: a
// comparison that cannot run is never a held bar, and a baseline that measured ANYTHING
// degrading to failed must flag.
//
// BV-030 (kept): "not_measured"/"n/a"/"baseline" rank STRICTLY BELOW "neutral" — a measured
// baseline degrading to an unmeasured current is a silent loss of the quality signal — but
// ABOVE failed/regressed, since failing to measure is not the same as measuring a loss. An
// unknown/future token folds to the same unmeasured rank so it can only ever flag a
// regression, never mask one.
const DOMINANCE_RANK: Record<string, number> = {
  dominant: 4,
  improved: 4,
  partial: 3,
  neutral: 2,
  'n/a': 1,
  'n-a': 1,
  not_measured: 1,
  unmeasured: 1,
  baseline: 1,
  failed: 0,
  regressed: 0,
}
const UNMEASURED_RANK = 1
function dominanceRank(status: string): number {
  const r = DOMINANCE_RANK[String(status || 'n/a')]
  return r === undefined ? UNMEASURED_RANK : r
}

export interface SuitePrompt {
  id: string
  prompt: string
}

export interface BaselineMetrics {
  dominance: string
  accuracy_lift: number
  savings_usd: number
  savings_pct: number
  latency_saved_ms: number
}

export interface Baseline {
  version: 1
  suite: string
  model: string
  savedAt: string
  prompts: Record<string, BaselineMetrics>
}

export interface SuiteResult {
  id: string
  prompt: string
  current: BaselineMetrics
  baseline?: BaselineMetrics
  regressed: boolean
  reasons: string[]
  isNew: boolean
}

export interface SuiteReport {
  suite: string
  model: string
  baselinePath: string
  baselineExisted: boolean
  baselineWritten: boolean
  total: number
  regressed: number
  results: SuiteResult[]
}

// One folded lane failure (C7). Lives in this shared lib module so the compare command and
// the suite runner type the exact same shape (compare-suite must not import the command).
export interface LaneError {
  code: string
  message: string
}
export interface LaneErrors {
  direct?: LaneError
  byte?: LaneError
}

// One direct-vs-Byte pass, injected so the suite logic is testable without the network.
// `errors` is optional so an older runner (or a test mock) without it still typechecks.
export type SuiteRunner = (
  body: Record<string, unknown>,
) => Promise<{ direct: any; byte: any; summary: any; errors?: LaneErrors }>

// Parse a prompt set. JSON files may be an array of strings or of {id?, prompt}. Plain text
// is one prompt per line; blank lines and `#` comments are skipped, and each line's number
// becomes a stable id when none is given.
export function parseSuite(raw: string, filename: string): SuitePrompt[] {
  const trimmed = raw.trim()
  const out: SuitePrompt[] = []
  const isJson = filename.toLowerCase().endsWith('.json') || trimmed.startsWith('[') || trimmed.startsWith('{')
  if (isJson) {
    let parsed: unknown
    try {
      parsed = JSON.parse(trimmed)
    } catch (err: any) {
      throw new Error(`Suite ${filename} is not valid JSON: ${err?.message ?? 'parse error'}`)
    }
    const arr = Array.isArray(parsed) ? parsed : Array.isArray((parsed as any)?.prompts) ? (parsed as any).prompts : []
    arr.forEach((item: any, i: number) => {
      if (typeof item === 'string') {
        if (item.trim()) out.push({ id: String(i + 1), prompt: item })
      } else if (item && typeof item === 'object' && typeof item.prompt === 'string' && item.prompt.trim()) {
        out.push({ id: String(item.id ?? item.name ?? i + 1), prompt: item.prompt })
      }
    })
    return out
  }
  let line = 0
  for (const rawLine of trimmed.split(/\r?\n/)) {
    line += 1
    const text = rawLine.trim()
    if (!text || text.startsWith('#')) continue
    out.push({ id: String(line), prompt: text })
  }
  return out
}

// Read a suite file off disk and parse it. Throws a clear error when the file is missing.
export function loadSuite(file: string): string[] {
  if (!existsSync(file)) throw new Error(`Suite file not found: ${file}`)
  const raw = readFileSync(file, 'utf8')
  const prompts = parseSuite(raw, file)
  return prompts.map((p) => `${p.id}\t${p.prompt}`)
}

// Stable on-disk location for a suite's baseline: <basename>-<8-char hash of the path> so two
// suites with the same basename in different dirs never collide.
export function baselineDir(): string {
  const dir = join(byteDir(), 'compare-baselines')
  mkdirSync(dir, { recursive: true, mode: 0o700 })
  return dir
}
export function baselinePathFor(suite: string): string {
  const hash = createHash('sha256').update(suite).digest('hex').slice(0, 8)
  const name = basename(suite).replace(/[^a-zA-Z0-9._-]+/g, '_')
  return join(baselineDir(), `${name}-${hash}.json`)
}

export function readBaseline(path: string): Baseline | undefined {
  if (!existsSync(path)) return undefined
  try {
    const parsed = JSON.parse(readFileSync(path, 'utf8'))
    if (parsed && typeof parsed === 'object' && parsed.prompts) return parsed as Baseline
  } catch {
    return undefined
  }
  return undefined
}

export function writeBaseline(path: string, baseline: Baseline): void {
  writeFileSync(path, JSON.stringify(baseline, null, 2), { mode: 0o600 })
}

// Pull the comparison metrics off a single run's panels. SUMMARY-FIRST for EVERY pair-basis
// field: the gateway's reconciliation pass writes compare_summary as the one place all
// pair-basis numbers (dominance, accuracy lift, savings, latency saved) land on a single
// basis, while the per-panel copies can be stale request-time values frozen on a different
// baseline. The byte panel stays as the fallback so an older server still renders.
// `accuracy_lift_fraction` is the unit-named field (a FRACTION, never a pct) and wins over
// the legacy `accuracy_lift` when both are present.
export function metricsFromRun(run: { byte: any; summary: any }): BaselineMetrics {
  const b = run.byte || {}
  const s = run.summary || {}
  return {
    dominance: String(s.dominance_status ?? b.dominance_status ?? 'n/a'),
    accuracy_lift: num(s.accuracy_lift_fraction ?? s.accuracy_lift ?? b.accuracy_lift_fraction ?? b.accuracy_lift),
    savings_usd: num(s.savings_usd ?? b.savings_usd),
    savings_pct: num(s.savings_pct ?? b.savings_pct),
    latency_saved_ms: num(s.latency_saved_ms ?? b.latency_saved_ms),
  }
}

// The core gate: does `current` regress against `baseline`? Two independent triggers: a
// drop in dominance rank, or accuracy lift falling more than the epsilon below baseline.
export function diffAgainstBaseline(current: BaselineMetrics, baseline: BaselineMetrics | undefined): { regressed: boolean; reasons: string[] } {
  if (!baseline) return { regressed: false, reasons: [] }
  const reasons: string[] = []
  if (dominanceRank(current.dominance) < dominanceRank(baseline.dominance)) {
    reasons.push(`dominance ${baseline.dominance} → ${current.dominance}`)
  }
  if (current.accuracy_lift < baseline.accuracy_lift - ACCURACY_EPSILON) {
    reasons.push(`accuracy lift ${(baseline.accuracy_lift * 100).toFixed(1)}% → ${(current.accuracy_lift * 100).toFixed(1)}%`)
  }
  return { regressed: reasons.length > 0, reasons }
}

// Run the suite end to end. First run (or --update-baseline) records the bar; otherwise every
// prompt is diffed against the saved baseline and regressions are flagged.
export async function runSuite(opts: {
  suite: string
  prompts: string[]
  model: string
  runner: SuiteRunner
  updateBaseline?: boolean
  onProgress?: (index: number, total: number) => void
}): Promise<SuiteReport> {
  const prompts: SuitePrompt[] = opts.prompts.map((line) => {
    const tab = line.indexOf('\t')
    return tab >= 0 ? { id: line.slice(0, tab), prompt: line.slice(tab + 1) } : { id: line, prompt: line }
  })
  const path = baselinePathFor(opts.suite)
  const existing = readBaseline(path)
  const baselineExisted = Boolean(existing)

  const results: SuiteResult[] = []
  const nextBaseline: Baseline = {
    version: 1,
    suite: opts.suite,
    model: opts.model,
    savedAt: new Date().toISOString(),
    prompts: {},
  }

  let i = 0
  for (const p of prompts) {
    i += 1
    opts.onProgress?.(i, prompts.length)
    const run = await opts.runner({ messages: [{ role: 'user', content: p.prompt }], model: opts.model })
    const base = existing?.prompts?.[p.id]

    // C7: an errored lane means the pair was never actually compared. The prompt is marked
    // regressed with an explicit "lane error" reason (so the suite exits non-zero instead of
    // gating on a confident zero row), its dominance is folded to "failed", and the run NEVER
    // sets or clears the bar: the previous baseline entry, when one exists, is carried forward
    // untouched, so a transient lane failure cannot erase or zero a recorded measurement.
    const laneErrs = run.errors ?? {}
    const erroredLanes = (['direct', 'byte'] as const).filter((lane) => laneErrs[lane])
    if (erroredLanes.length > 0) {
      const detail = erroredLanes.map((lane) => `${lane}: ${laneErrs[lane]!.code}`).join(', ')
      if (base) nextBaseline.prompts[p.id] = base
      results.push({
        id: p.id,
        prompt: p.prompt,
        current: { ...metricsFromRun(run), dominance: 'failed' },
        baseline: base,
        regressed: true,
        reasons: [`lane error (${detail})`],
        isNew: !base,
      })
      continue
    }

    const current = metricsFromRun(run)
    nextBaseline.prompts[p.id] = current
    const { regressed, reasons } = diffAgainstBaseline(current, base)
    results.push({ id: p.id, prompt: p.prompt, current, baseline: base, regressed, reasons, isNew: !base })
  }

  // Persist when there is no baseline yet (record the bar) or when explicitly refreshing.
  // Never silently overwrite an existing baseline on a normal gating run.
  const shouldWrite = opts.updateBaseline || !baselineExisted
  if (shouldWrite) writeBaseline(path, nextBaseline)

  return {
    suite: opts.suite,
    model: opts.model,
    baselinePath: path,
    baselineExisted,
    baselineWritten: shouldWrite,
    total: results.length,
    regressed: results.filter((r) => r.regressed).length,
    results,
  }
}

// Human-readable suite report. Kept dependency-free (no colors) so it reads cleanly in CI
// logs and when piped; the command layer prints it verbatim.
export function formatSuiteText(report: SuiteReport): string {
  const lines: string[] = []
  lines.push('')
  if (!report.baselineExisted) {
    lines.push(`  Recorded baseline for ${report.total} prompt(s) → ${report.baselinePath}`)
    lines.push('  Re-run to gate future changes against this bar.')
  } else if (report.baselineWritten) {
    lines.push(`  Updated baseline for ${report.total} prompt(s) → ${report.baselinePath}`)
  } else {
    lines.push(`  Suite ${basename(report.suite)} · ${report.total} prompt(s) vs baseline`)
  }
  lines.push('')
  for (const r of report.results) {
    const tag = r.isNew ? 'NEW ' : r.regressed ? 'FAIL' : 'OK  '
    const lift = `${r.current.accuracy_lift >= 0 ? '+' : ''}${(r.current.accuracy_lift * 100).toFixed(1)}%`
    const head = `  ${tag} [${r.id}] ${r.prompt.length > 56 ? r.prompt.slice(0, 53) + '…' : r.prompt}`
    lines.push(`${head}`)
    // BV-059: savings renders through the ONE shared formatter so the suite report matches the
    // money shown everywhere else (was a local 6-decimal toFixed).
    lines.push(`       dominance ${r.current.dominance} · accuracy ${lift} · saved ${fmtUsd(r.current.savings_usd)}`)
    for (const reason of r.reasons) lines.push(`       ↳ ${reason}`)
  }
  lines.push('')
  if (report.baselineExisted) {
    lines.push(report.regressed > 0 ? `  ${report.regressed}/${report.total} regressed against baseline.` : `  All ${report.total} held or improved against baseline.`)
    lines.push('')
  }
  return lines.join('\n')
}
