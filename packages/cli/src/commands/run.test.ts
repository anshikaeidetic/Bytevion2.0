import assert from 'node:assert/strict'
import { test } from 'node:test'

import { parseToolChoice, parseTools, resolveStreamModel } from './run'

// ======================================================================================
// BV-024: run --json must report the RESOLVED model alias for a streamed run, not the literal
// "auto" the user typed. resolveStreamModel digs the routed model out of whatever shape the
// gateway surfaced it in (a resolved-model hint on the final usage, or a chunk.model that is
// more specific than the request), and only falls back to the requested value as a last resort.
// ======================================================================================

test('BV-024: prefers a chunk.model that differs from the requested "auto"', () => {
  const chunks = [
    { model: 'auto', choices: [{ delta: { content: 'hi' } }] },
    { model: 'byte-2-deepseek-v4-flash', choices: [{ delta: {}, finish_reason: 'stop' }] },
  ]
  assert.equal(resolveStreamModel(chunks, {}, 'auto'), 'byte-2-deepseek-v4-flash')
})

test('BV-024: a resolved-model hint on the final usage wins over the echoed request model', () => {
  const chunks = [{ model: 'auto' }, { model: 'auto', usage: { prompt_tokens: 3 } }]
  const usage = { prompt_tokens: 3, byte_resolved_model: 'byte-2-deepseek-v4-flash' }
  assert.equal(resolveStreamModel(chunks, usage, 'auto'), 'byte-2-deepseek-v4-flash')
})

test('BV-024: reads alternate resolved-model hint keys (routed_model / selected_alias)', () => {
  assert.equal(resolveStreamModel([{ routed_model: 'm-routed' }], {}, 'auto'), 'm-routed')
  assert.equal(resolveStreamModel([], { selected_alias: 'm-sel' }, 'auto'), 'm-sel')
})

test('BV-024: falls back to the requested model only when the stream surfaced nothing more specific', () => {
  // Every chunk just echoes "auto" with no hint: we have nothing better to report.
  const chunks = [{ model: 'auto' }, { model: 'auto', choices: [{ delta: {} }] }]
  assert.equal(resolveStreamModel(chunks, {}, 'auto'), 'auto')
})

test('BV-024: with an explicit --model and a matching echo, reports that model (never empty)', () => {
  const chunks = [{ model: 'gpt-4o' }]
  assert.equal(resolveStreamModel(chunks, {}, 'gpt-4o'), 'gpt-4o')
})

test('BV-024: an empty stream falls back to the requested model (never undefined/empty)', () => {
  assert.equal(resolveStreamModel([], {}, 'auto'), 'auto')
  assert.equal(resolveStreamModel([], undefined, 'gpt-4o'), 'gpt-4o')
})

// --- regression guards for the existing --tools / --tool-choice parsers (unchanged) -------

test('parseTools rejects non-JSON and non-array with a usage error', () => {
  assert.throws(() => parseTools('not json'), (e: any) => e.code === 'BYTE_USAGE' && e.exit === 2)
  assert.throws(() => parseTools('{"not":"an array"}'), (e: any) => e.code === 'BYTE_USAGE' && e.exit === 2)
  assert.deepEqual(parseTools('[{"type":"function"}]'), [{ type: 'function' }])
})

test('parseToolChoice accepts keywords and JSON objects, rejects junk', () => {
  assert.equal(parseToolChoice('auto'), 'auto')
  assert.equal(parseToolChoice('none'), 'none')
  assert.deepEqual(parseToolChoice('{"type":"function","function":{"name":"f"}}'), { type: 'function', function: { name: 'f' } })
  assert.throws(() => parseToolChoice('banana'), (e: any) => e.code === 'BYTE_USAGE' && e.exit === 2)
})
