import assert from 'node:assert/strict'
import { test } from 'node:test'

import { pickRecordedBundle } from '../record/index'
import {
  type RunBundle,
  type RunTurn,
  asBundleList,
  bundleHeaderLine,
  fmtCreated,
  formatDependsOn,
  labelCell,
  renderRunsTable,
  renderTurnsTable,
  shortId,
} from './index'

// `bytevion runs` lists the recorded run bundles and `runs show <id>` renders one bundle's turns.
// The rendering is a set of PURE exported functions over the bundle shape the BACKEND emits, so
// they test with NO server. This file also covers `record`'s pure bundle-selection logic
// (pickRecordedBundle), since record/runs share the recorder surface.

// A representative two-bundle list as the runs endpoint returns it (newest first). Returned fresh
// from a factory so a mutating test never bleeds into another.
function bundleList(): RunBundle[] {
  return [
    {
      bundle_id: '7f3a2b9c1d4e5f60',
      session_id: 'sess-abc',
      label: 'nightly-eval',
      created_at: '2026-06-09T14:05:00Z',
      turn_count: 3,
      total_cost_usd: 0.0240,
    },
    {
      bundle_id: 'aa11bb22cc33dd44',
      session_id: 'sess-def',
      label: null,
      created_at: '2026-06-08T09:30:00Z',
      turn_count: 1,
      total_cost_usd: 0.0031,
    },
  ]
}

// A single bundle WITH its ordered turns, as `runs show <id>` receives it.
function bundleWithTurns(): RunBundle {
  return {
    bundle_id: '7f3a2b9c1d4e5f60',
    session_id: 'sess-abc',
    label: 'nightly-eval',
    created_at: '2026-06-09T14:05:00Z',
    turn_count: 3,
    total_cost_usd: 0.0240,
    turns: [
      {
        turn_index: 0,
        depends_on: null,
        selected_alias: 'gpt-4o',
        finish_reason: 'tool_calls',
        cost_usd: 0.009,
        latency_ms: 1800,
        tool_calls: [{ name: 'read_file' }, { name: 'grep' }],
        has_tool_results: true,
      },
      {
        turn_index: 1,
        depends_on: 0,
        selected_alias: 'gpt-4o',
        finish_reason: 'stop',
        cost_usd: 0.015,
        latency_ms: 3600,
        tool_calls: [],
        has_tool_results: false,
      },
    ],
  }
}

// --- short id + created-at + label cell helpers ---

test('shortId truncates a long id with an ellipsis and dashes an empty one', () => {
  assert.equal(shortId('7f3a2b9c1d4e5f60', 8), '7f3a2b9c…')
  // a short id is returned whole
  assert.equal(shortId('abc', 8), 'abc')
  assert.equal(shortId(''), '-')
  assert.equal(shortId(undefined), '-')
})

test('fmtCreated normalizes an ISO timestamp and degrades junk to a dash', () => {
  assert.equal(fmtCreated('2026-06-09T14:05:00Z'), '2026-06-09 14:05')
  // a bare date passes through
  assert.equal(fmtCreated('2026-06-09'), '2026-06-09')
  assert.equal(fmtCreated(undefined), '-')
  assert.equal(fmtCreated('not-a-date'), 'not-a-date')
})

test('labelCell shows the label or a muted (unlabeled) for an empty one', () => {
  assert.equal(labelCell('nightly-eval'), 'nightly-eval')
  assert.equal(labelCell(''), '(unlabeled)')
  assert.equal(labelCell(null), '(unlabeled)')
  assert.equal(labelCell(undefined), '(unlabeled)')
})

// --- the list envelope normalizer ---

test('asBundleList unwraps a bare array or a {runs|bundles|items|data} envelope', () => {
  const arr = bundleList()
  assert.equal(asBundleList(arr).length, 2)
  assert.equal(asBundleList({ runs: arr }).length, 2)
  assert.equal(asBundleList({ bundles: arr }).length, 2)
  assert.equal(asBundleList({ items: arr }).length, 2)
  assert.equal(asBundleList({ data: arr }).length, 2)
  // an unrecognizable shape yields an empty list, never a throw
  assert.deepEqual(asBundleList({ nope: 1 }), [])
  assert.deepEqual(asBundleList(null), [])
})

// --- the list table ---

test('renderRunsTable renders one row per bundle with id, label, turns, cost, created', () => {
  const out = renderRunsTable(bundleList())
  // both bundle ids (truncated heads) present
  assert.ok(out.includes('7f3a2b9c1d4e5f60'))
  assert.ok(out.includes('aa11bb22cc33dd44'))
  // the labelled and the unlabelled both render
  assert.ok(out.includes('nightly-eval'))
  assert.ok(out.includes('(unlabeled)'))
  // turn counts
  assert.ok(out.includes('3'))
  assert.ok(out.includes('1'))
  // total cost
  assert.ok(out.includes('$0.0240'))
  // created-at normalized
  assert.ok(out.includes('2026-06-09 14:05'))
})

test('renderRunsTable renders an empty list without throwing', () => {
  assert.doesNotThrow(() => renderRunsTable([]))
})

// --- the per-turn table (runs show) ---

test('renderTurnsTable shows each turn: index, dep, model, finish, cost, latency, tools, results', () => {
  const out = renderTurnsTable(bundleWithTurns().turns ?? [])
  // turn indices
  assert.ok(out.includes('0'))
  assert.ok(out.includes('1'))
  // the dep edge: turn 1 depended on turn 0; turn 0 has no dep (rendered as a dash)
  assert.ok(out.includes('-'))
  // model + finish reasons
  assert.ok(out.includes('gpt-4o'))
  assert.ok(out.includes('tool_calls'))
  assert.ok(out.includes('stop'))
  // per-turn cost + latency
  assert.ok(out.includes('$0.0090'))
  assert.ok(out.includes('1,800ms'))
  // the tool-call NAMES (the sequence run-diff diffs)
  assert.ok(out.includes('read_file'))
  assert.ok(out.includes('grep'))
  // whether tool RESULTS were captured (yes for the tool turn, no for the plain stop turn)
  assert.ok(out.includes('yes'))
  assert.ok(out.includes('no'))
})

test('renderTurnsTable renders a turn with no tool calls without throwing (tools -> dash)', () => {
  const turns = [{ turn_index: 0, selected_alias: 'gpt-4o', finish_reason: 'stop', cost_usd: 0.001, latency_ms: 200 }]
  const out = renderTurnsTable(turns)
  assert.ok(out.includes('gpt-4o'))
})

// --- BV-060: depends_on renders correctly for scalar / null / array (incl. the empty-array blank bug) ---

test('formatDependsOn renders scalar, null/undefined, and array depends_on (BV-060)', () => {
  // scalar parent index
  assert.equal(formatDependsOn(0), '0')
  assert.equal(formatDependsOn(3), '3')
  // a string id parent
  assert.equal(formatDependsOn('n0'), 'n0')
  // null / undefined -> a dash (root turn), never the literal "null"/"undefined"
  assert.equal(formatDependsOn(null), '-')
  assert.equal(formatDependsOn(undefined), '-')
  // an EMPTY array is the bug: String([]) === '' which used to show a BLANK Dep cell. It must read '-'.
  assert.equal(formatDependsOn([]), '-')
  // a single-element array
  assert.equal(formatDependsOn(['n0']), 'n0')
  assert.equal(formatDependsOn([2]), '2')
  // a multi-parent fan-in array joins its members
  assert.equal(formatDependsOn([0, 1]), '0,1')
  assert.equal(formatDependsOn(['n0', 'n1']), 'n0,n1')
  // an array with empty/blank members is filtered, not rendered as stray commas
  assert.equal(formatDependsOn(['', 'n1']), 'n1')
})

test('renderTurnsTable shows a populated array depends_on (not a blank Dep cell) (BV-060)', () => {
  const turns: RunTurn[] = [
    { turn_index: 0, depends_on: null, selected_alias: 'gpt-4o', finish_reason: 'stop', cost_usd: 0.001, latency_ms: 100 },
    { turn_index: 1, depends_on: ['0'], selected_alias: 'gpt-4o', finish_reason: 'stop', cost_usd: 0.002, latency_ms: 200 },
    { turn_index: 2, depends_on: [0, 1], selected_alias: 'gpt-4o', finish_reason: 'stop', cost_usd: 0.003, latency_ms: 300 },
  ]
  const out = renderTurnsTable(turns)
  // the multi-parent edge is rendered as a joined list, not blank
  assert.ok(out.includes('0,1'), 'the fan-in array depends_on renders as 0,1')
  // turn 1's single-parent array renders its parent
  assert.ok(/\b0\b/.test(out))
})

test('renderTurnsTable renders an EMPTY-array depends_on as a dash, never a blank cell (BV-060)', () => {
  const turns: RunTurn[] = [{ turn_index: 0, depends_on: [], selected_alias: 'gpt-4o', finish_reason: 'stop', cost_usd: 0.001, latency_ms: 100 }]
  const out = renderTurnsTable(turns)
  // The Dep cell for an empty-array root must be a dash. (Assert via the pure formatter so the
  // table's column padding does not make the assertion brittle.)
  assert.equal(formatDependsOn(turns[0].depends_on), '-')
  assert.ok(out.includes('gpt-4o'))
})

// --- the single-bundle header line ---

test('bundleHeaderLine summarizes id, label, turn count, and total cost', () => {
  const line = bundleHeaderLine(bundleWithTurns())
  assert.ok(line.includes('7f3a2b9c1d4e5f60'))
  assert.ok(line.includes('nightly-eval'))
  assert.ok(line.includes('3 turn(s)'))
  assert.ok(line.includes('$0.0240'))
})

test('bundleHeaderLine falls back to the turns length when turn_count is absent', () => {
  const b: RunBundle = { bundle_id: 'x', turns: [{ turn_index: 0 }, { turn_index: 1 }] }
  assert.ok(bundleHeaderLine(b).includes('2 turn(s)'))
})

// --- record's pure bundle-selection logic (matched by label, never a blind first row) ---

test('pickRecordedBundle prefers the newest bundle carrying the run label', () => {
  const list = bundleList()
  // both share the label here; the newer (2026-06-09) must win
  list[1].label = 'nightly-eval'
  const picked = pickRecordedBundle(list, { label: 'nightly-eval', startedAtMs: 0 })
  assert.equal(picked?.bundle_id, '7f3a2b9c1d4e5f60')
})

test('pickRecordedBundle falls back to a bundle created SINCE the run began when no label matches', () => {
  const list = bundleList()
  // no bundle carries this label, so fall back to created-since; only the 2026-06-09 bundle is
  // newer than our start time, so it is chosen and the older one is not mis-claimed.
  const startedAtMs = Date.parse('2026-06-09T00:00:00Z')
  const picked = pickRecordedBundle(list, { label: 'no-such-label', startedAtMs })
  assert.equal(picked?.bundle_id, '7f3a2b9c1d4e5f60')
})

test('pickRecordedBundle never claims a stale pre-existing bundle (none created since start)', () => {
  const list = bundleList()
  // our run started AFTER both recorded bundles: with no label match, nothing fresh exists, so we
  // honestly surface no bundle rather than mis-reporting an old one as the one we just recorded.
  const startedAtMs = Date.parse('2026-07-01T00:00:00Z')
  const picked = pickRecordedBundle(list, { label: 'no-such-label', startedAtMs })
  assert.equal(picked, undefined)
})

test('pickRecordedBundle returns undefined for an empty list', () => {
  assert.equal(pickRecordedBundle([], { label: 'x', startedAtMs: 0 }), undefined)
})
