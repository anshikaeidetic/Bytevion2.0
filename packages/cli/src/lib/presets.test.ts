import assert from 'node:assert/strict'
import { test } from 'node:test'

import {
  LOCKING_PRESET_VALUES,
  OPTIMIZATION_DESCRIPTIONS,
  PRESET_CARDS,
  PRESET_VALUES,
  optimizationDescription,
  presetCard,
} from './presets'

// G2-A (custom/manual mode) + G1-C (per-optimization descriptions). The backend `manual`
// mode bypasses the preset locks end to end; the only CLI gap was the picker not offering it.
// These cover that the `manual` card auto-flows into the selectable values and that every
// layer renders a concise one-line description in `opt show`.

test('G2-A: a manual/Custom card exists and auto-flows into the selectable preset values', () => {
  const manual = presetCard('manual')
  assert.ok(manual, 'manual card must exist')
  assert.equal(manual!.value, 'manual')
  assert.equal(manual!.label, 'Custom')
  assert.match(manual!.hint, /opt set/)
  // Auto-flow: `opt preset` restricts to PRESET_VALUES, so manual is now selectable.
  assert.ok(PRESET_VALUES.includes('manual'), '`bytevion opt preset manual` must be selectable')
})

test('G2-A: the five locking presets are still offered and exclude manual', () => {
  // Never-worse: the original five modes remain present and in order.
  for (const v of ['maximum', 'max_savings', 'balanced', 'lowest_latency', 'reliability_first']) {
    assert.ok(PRESET_VALUES.includes(v), `${v} must remain a selectable preset`)
  }
  // The lock set is exactly the five non-custom presets.
  assert.deepEqual(
    [...LOCKING_PRESET_VALUES].sort(),
    ['balanced', 'lowest_latency', 'max_savings', 'maximum', 'reliability_first'],
  )
  assert.ok(!LOCKING_PRESET_VALUES.includes('manual'), 'manual must not be treated as a locking preset')
})

test('G2-A: card values and descriptions carry no stray "byte " literal (rename hygiene)', () => {
  for (const card of PRESET_CARDS) {
    for (const field of [card.label, card.hint, card.blurb]) {
      assert.ok(!/\bbyte /.test(field), `card field must not hardcode "byte ": ${field}`)
    }
  }
})

test('G1-C: every documented layer has a concise one-line description', () => {
  for (const [key, desc] of Object.entries(OPTIMIZATION_DESCRIPTIONS)) {
    assert.equal(typeof desc, 'string')
    assert.ok(desc.length > 0, `${key} description must be non-empty`)
    // One line only.
    assert.ok(!desc.includes('\n'), `${key} description must be a single line`)
  }
  // Spot-check a few canonical layer keys returned by the backend overview.
  assert.match(optimizationDescription('verified_reuse')!, /Skip the provider/)
  assert.match(optimizationDescription('voice_silence_gate')!, /silence/i)
  assert.match(optimizationDescription('media_cache')!, /cache/i)
})

test('G1-C: description lookup resolves like opt show (map first, then plain_label fallback)', () => {
  // Mirrors opt/show.ts: optimizationDescription(key) ?? plain_label.
  const known = { key: 'session_memory', plain_label: 'ignored when a CLI description exists' }
  const resolvedKnown = optimizationDescription(known.key) ?? known.plain_label
  assert.match(resolvedKnown, /workspace facts/)

  // An unknown/new key falls back to the payload's plain_label (never-worse for new layers).
  const unknown = { key: 'future_layer_xyz', plain_label: 'A brand-new optimization layer.' }
  const resolvedUnknown = optimizationDescription(unknown.key) ?? unknown.plain_label
  assert.equal(resolvedUnknown, 'A brand-new optimization layer.')

  // Undefined key resolves to undefined (no crash).
  assert.equal(optimizationDescription(undefined), undefined)
})
