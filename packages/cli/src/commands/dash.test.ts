import assert from 'node:assert/strict'
import { test } from 'node:test'

import { makeInFlightGuard, renderDashText } from './dash'
import { summaryRevenue } from './bill'
import { fmtUsd } from '../lib/output'
import type { DashData } from '../lib/tui'

// ==========================================================================================
// BV-059: money formatting differed 3 ways across commands (compare toFixed(6), output.fmtUsd,
// dash toFixed(4)). dash now renders every dollar value through the SHARED fmtUsd, so the same
// number reads identically on dash and on requests/metrics/usage.
// ==========================================================================================

function dashData(over: Partial<DashData> = {}): DashData {
  return {
    gateway: 'healthy',
    requests: 10,
    cacheHitRate: 0.5,
    savedTotal: 0,
    tokensTotal: 1234,
    costTotal: 0,
    savingsSeries: [],
    providers: 2,
    models: 3,
    recent: [],
    layers: [],
    ...over,
  }
}

const REV = summaryRevenue(undefined) // all-zero revenue snapshot (old-server safe)

test('dash renders the saved total via the shared fmtUsd (BV-059), not a bespoke toFixed(4)', () => {
  // A sub-cent value: fmtUsd uses 4 dp for <$1. The OLD dash also used toFixed(4) for the headline
  // but a DIFFERENT precision/format elsewhere; the contract now is "exactly fmtUsd everywhere".
  const tiny = 0.000012
  const out = renderDashText(dashData({ savedTotal: tiny }), REV, { plain: true })
  // The headline savings reads exactly as fmtUsd would render it.
  assert.ok(out.includes(`saved ${fmtUsd(tiny)} `), `expected "saved ${fmtUsd(tiny)}" in:\n${out}`)
  // And there is NO raw 6-dp/bespoke money token for the saved value.
  assert.ok(!out.includes('$0.000012'), 'dash must not show a bespoke 6-dp money value for the saved total')
})

test('dash burn-down line also uses fmtUsd for the saved total', () => {
  const v = 12.5
  const out = renderDashText(dashData({ savedTotal: v, savingsSeries: [1, 5, v] }), REV, { plain: true })
  // >= $1 -> fmtUsd uses 2 dp ("$12.50"). The burn-down saved value matches fmtUsd exactly.
  assert.ok(out.includes(`${fmtUsd(v)} saved`), `expected "${fmtUsd(v)} saved" in:\n${out}`)
  assert.ok(out.includes('saved $12.50 '), 'headline saved total uses fmtUsd 2-dp for >=$1')
})

test('dash money matches fmtUsd for a >=$1 and a <$1 value identically (cross-surface parity)', () => {
  for (const v of [0.0001, 0.5, 1, 1.005, 123.456]) {
    const out = renderDashText(dashData({ savedTotal: v }), REV, { plain: true })
    assert.ok(out.includes(`saved ${fmtUsd(v)} `), `saved total must equal fmtUsd(${v})=${fmtUsd(v)}`)
  }
})

test('dash renders without throwing on an empty/zero snapshot', () => {
  const out = renderDashText(dashData(), REV, { plain: true })
  assert.match(out, /bytevion dash - gateway healthy/)
  // Zero savings + empty series: no burn-down line, but the headline still renders saved $0.0000.
  assert.ok(out.includes(`saved ${fmtUsd(0)} `))
})

// ==========================================================================================
// BV-074: the dashboard refresh port is called once per tick; against a slow gateway a tick
// could fire before the prior load resolved, re-entering load() and amplifying requests every
// tick. makeInFlightGuard coalesces overlapping calls into ONE outstanding promise.
// ==========================================================================================

test('makeInFlightGuard coalesces concurrent calls into a single in-flight invocation', async () => {
  let calls = 0
  let release!: (v: number) => void
  const gate = new Promise<number>((r) => (release = r))
  const guarded = makeInFlightGuard(async () => {
    calls += 1
    return gate
  })

  // Three "ticks" fire while the first load is still pending.
  const a = guarded()
  const b = guarded()
  const c = guarded()
  // Only ONE underlying invocation happened; the others reused the in-flight promise.
  assert.equal(calls, 1, 'overlapping ticks coalesced into one fetch fan-out')
  // All three callers observe the same eventual result.
  release(42)
  assert.deepEqual(await Promise.all([a, b, c]), [42, 42, 42])
})

test('makeInFlightGuard runs a fresh invocation once the prior one settles', async () => {
  let calls = 0
  const guarded = makeInFlightGuard(async () => {
    calls += 1
    return calls
  })
  assert.equal(await guarded(), 1)
  // The guard cleared on settle, so the next tick triggers a new load.
  assert.equal(await guarded(), 2)
  assert.equal(calls, 2)
})

test('makeInFlightGuard clears the guard even when the invocation rejects (no permanent stick)', async () => {
  let calls = 0
  const guarded = makeInFlightGuard(async () => {
    calls += 1
    throw new Error(`boom ${calls}`)
  })
  await assert.rejects(guarded(), /boom 1/)
  // A rejected load must not wedge the guard; the next tick can retry.
  await assert.rejects(guarded(), /boom 2/)
  assert.equal(calls, 2)
})
