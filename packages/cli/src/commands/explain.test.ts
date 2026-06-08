import assert from 'node:assert/strict'
import { test } from 'node:test'

import { asObject, computeResidual, signedInt, signedUsd } from './explain'

// explain's rendering is driven by pure helpers (signed deltas, residual reconciliation,
// defensive JSON parsing). They test without a server; the command wires the api client to
// feed them. NEVER-WORSE: a missing/sparse field must render cleanly (0 / {}), never NaN.

test('signedUsd shows an explicit sign and neutral zero', () => {
  assert.equal(signedUsd(0), '0')
  assert.equal(signedUsd(-0), '0')
  assert.equal(signedUsd(0.0123), '+$0.0123')
  assert.equal(signedUsd(-0.0123), '-$0.0123')
  assert.equal(signedUsd(2), '+$2.00')
  // Non-numeric / missing folds to a clean 0.
  assert.equal(signedUsd(undefined), '0')
  assert.equal(signedUsd('not a number'), '0')
})

test('signedInt groups thousands, signs, and appends a unit', () => {
  assert.equal(signedInt(0, 'ms'), '0')
  assert.equal(signedInt(1500, 'ms'), '+1,500ms')
  assert.equal(signedInt(-2048, 'tok'), '-2,048tok')
  assert.equal(signedInt(undefined, 'ms'), '0')
})

test('computeResidual prefers the server residual when present', () => {
  const r = computeResidual({ attributed_total_usd: 0.8, measured_total_usd: 1.0, unattributed_usd: 0.2 })
  assert.deepEqual(r, { attributed: 0.8, measured: 1.0, unattributed: 0.2 })
})

test('computeResidual reconciles measured - attributed when unattributed is absent', () => {
  const r = computeResidual({ attributed_total_usd: 0.7, measured_total_usd: 1.0 })
  assert.equal(r.attributed, 0.7)
  assert.equal(r.measured, 1.0)
  // measured - attributed, within float tolerance.
  assert.ok(Math.abs(r.unattributed - 0.3) < 1e-9)
})

test('computeResidual on an empty/undefined block is all zeros (never-worse)', () => {
  assert.deepEqual(computeResidual(undefined), { attributed: 0, measured: 0, unattributed: 0 })
  assert.deepEqual(computeResidual({}), { attributed: 0, measured: 0, unattributed: 0 })
})

test('asObject parses a JSON string, passes an object through, and tolerates garbage', () => {
  assert.deepEqual(asObject('{"reason":"strong route","n":2}'), { reason: 'strong route', n: 2 })
  assert.deepEqual(asObject({ already: 'parsed' }), { already: 'parsed' })
  // Arrays, malformed JSON, and non-strings all fold to an empty object so the report
  // keeps rendering.
  assert.deepEqual(asObject('[1,2,3]'), {})
  assert.deepEqual(asObject('not json'), {})
  assert.deepEqual(asObject(undefined), {})
  assert.deepEqual(asObject(42), {})
})
