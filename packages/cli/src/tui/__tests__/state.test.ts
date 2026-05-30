import assert from 'node:assert/strict'
import { test } from 'node:test'

import { initialState, reducer, selectSummary, type State } from '../state.js'

const base = (over: Partial<State> = {}): State => ({ ...initialState({ signedIn: false }), ...over })

test('initialState seeds maximum preset and pending provider', () => {
  const s = initialState({ signedIn: true, email: 'a@b.co', byteKey: 'byte_sk_live_x' })
  assert.equal(s.step, 'welcome')
  assert.equal(s.signedIn, true)
  assert.equal(s.email, 'a@b.co')
  assert.equal(s.preset, 'maximum')
  assert.equal(s.providerStatus, 'pending')
  assert.equal(s.byteKey, 'byte_sk_live_x')
  assert.equal(s.byteKeyRevealed, false)
})

test('happy path advances welcome→signin→provider→model→key→preset→integrate→done', () => {
  let s = base()
  s = reducer(s, { type: 'GOTO', step: 'signin' })
  assert.equal(s.step, 'signin')
  s = reducer(s, { type: 'SIGNED_IN', email: 'me@byte.co' })
  assert.equal(s.step, 'provider')
  assert.equal(s.signedIn, true)
  assert.equal(s.email, 'me@byte.co')

  s = reducer(s, { type: 'PICK_PROVIDER', id: 'openai', baseUrl: undefined })
  assert.equal(s.providerChoice, 'openai')

  s = reducer(s, { type: 'PROVIDER_RESULT', status: 'connected', models: [{ id: 1, byte_alias: 'byte-gpt' }], connId: 7 })
  assert.equal(s.step, 'model')
  assert.equal(s.providerStatus, 'connected')
  assert.equal(s.connId, 7)
  assert.equal(s.models.length, 1)

  s = reducer(s, { type: 'PICK_MODEL', model: 'byte-gpt' })
  assert.equal(s.step, 'key')
  assert.equal(s.model, 'byte-gpt')

  s = reducer(s, { type: 'KEY_CREATED', key: 'byte_sk_live_abc' })
  assert.equal(s.byteKey, 'byte_sk_live_abc')
  assert.equal(s.byteKeyRevealed, true)
  // KEY_CREATED reveals but does not auto-advance; NEXT moves on.
  s = reducer(s, { type: 'NEXT' })
  assert.equal(s.step, 'preset')

  s = reducer(s, { type: 'PICK_PRESET', preset: 'balanced' })
  assert.equal(s.step, 'integrate')
  assert.equal(s.preset, 'balanced')

  s = reducer(s, { type: 'PICK_CONNECT', connect: 'opencode' })
  assert.equal(s.step, 'done')

  const summary = selectSummary(s)
  assert.equal(summary.provider, 'connected')
  assert.equal(summary.model, 'byte-gpt')
  assert.equal(summary.preset, 'balanced')
  assert.equal(summary.byteKeyCreated, true)
  assert.equal(summary.connect, 'opencode')
})

test('PROVIDER_RESULT connected without models skips the model step', () => {
  const s = reducer(base({ step: 'provider' }), { type: 'PROVIDER_RESULT', status: 'connected', models: [], connId: 3 })
  assert.equal(s.step, 'key')
})

test('PROVIDER_RESULT saved routes to key and summary reports saved', () => {
  const s = reducer(base({ step: 'provider' }), { type: 'PROVIDER_RESULT', status: 'saved', models: [], connId: 9 })
  assert.equal(s.step, 'key')
  assert.equal(s.providerStatus, 'saved')
  assert.equal(selectSummary(s).provider, 'saved')
})

test('ERROR is non-fatal: keeps the step, drops busy, records message', () => {
  const s = reducer(base({ step: 'provider', busy: true }), { type: 'ERROR', from: 'provider', message: 'bad key' })
  assert.equal(s.step, 'provider')
  assert.equal(s.busy, false)
  assert.deepEqual(s.error, { from: 'provider', message: 'bad key' })
  // a following NEXT clears the error
  const cleared = reducer(s, { type: 'CLEAR_ERROR' })
  assert.equal(cleared.error, undefined)
})

test('PROVIDER_RETRY returns to the provider step with a pending status', () => {
  const errored = reducer(base({ step: 'provider' }), { type: 'ERROR', from: 'provider', message: 'unreachable' })
  const retry = reducer(errored, { type: 'PROVIDER_RETRY' })
  assert.equal(retry.step, 'provider')
  assert.equal(retry.providerStatus, 'pending')
  assert.equal(retry.error, undefined)
})

test('PROVIDER_SKIP marks skipped and summary downgrades pending→skipped', () => {
  const s = reducer(base({ step: 'provider' }), { type: 'PROVIDER_SKIP' })
  assert.equal(s.providerStatus, 'skipped')
  assert.equal(s.step, 'key')
  assert.equal(selectSummary(s).provider, 'skipped')

  // a never-touched provider (still pending) also reports as skipped in the summary
  assert.equal(selectSummary(base()).provider, 'skipped')
})

test('selectSummary drops a "skip" connect choice', () => {
  const s = reducer(base({ step: 'integrate' }), { type: 'PICK_CONNECT', connect: 'skip' })
  assert.equal(selectSummary(s).connect, undefined)
})
