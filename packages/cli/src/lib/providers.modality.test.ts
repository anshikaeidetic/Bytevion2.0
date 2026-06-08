import assert from 'node:assert/strict'
import { test } from 'node:test'

import { classifyModel, isChatModel, modelPickOptions } from './providers'

// P1-C (CLI half): the default-model picker must not silently wire a non-chat model. These
// cover the pure classifier + the picker option builder that deprioritizes/tags non-chat
// models. NEVER-WORSE: an unrecognized model is treated as chat and stays selectable.

test('classifyModel honors an explicit modality/kind/type field', () => {
  assert.equal(classifyModel({ modality: 'embedding', model_id: 'misnamed-chat' }), 'embedding')
  assert.equal(classifyModel({ kind: 'image' }), 'image')
  assert.equal(classifyModel({ type: 'realtime' }), 'realtime')
  // An explicit chat declaration wins over a misleading id.
  assert.equal(classifyModel({ modality: 'chat', model_id: 'image-gen-7' }), 'chat')
})

test('classifyModel falls back to an id/alias keyword scan', () => {
  assert.equal(classifyModel({ model_id: 'text-embedding-3-large' }), 'embedding')
  assert.equal(classifyModel({ byte_alias: 'byte-rerank-v1' }), 'embedding')
  assert.equal(classifyModel({ model_id: 'gpt-image-1' }), 'image')
  assert.equal(classifyModel({ model_id: 'dall-e-3' }), 'image')
  assert.equal(classifyModel({ model_id: 'gpt-4o-realtime-preview' }), 'realtime')
  assert.equal(classifyModel({ model_id: 'whisper-1' }), 'realtime')
  assert.equal(classifyModel({ model_id: 'sora-video' }), 'video')
  assert.equal(classifyModel({ model_id: 'gpt-4o-search-preview' }), 'search')
})

test('classifyModel defaults to chat when there is no signal (never-worse)', () => {
  assert.equal(classifyModel({ model_id: 'deepseek-chat', byte_alias: 'byte-2-deepseek-chat' }), 'chat')
  assert.equal(classifyModel({ model_id: 'claude-3-7-sonnet' }), 'chat')
  assert.equal(classifyModel({}), 'chat')
  assert.equal(isChatModel({ model_id: 'gpt-4o-mini' }), true)
  assert.equal(isChatModel({ model_id: 'text-embedding-3-small' }), false)
})

test('modelPickOptions lists chat models first and tags non-chat ones', () => {
  const opts = modelPickOptions([
    { byte_alias: 'byte-embed', model_id: 'text-embedding-3-large' },
    { byte_alias: 'byte-chat', model_id: 'deepseek-chat' },
    { byte_alias: 'byte-img', model_id: 'dall-e-3' },
    { byte_alias: 'byte-chat-2', model_id: 'gpt-4o' },
  ])
  // Chat models come first, preserving their relative order. The selectable VALUE stays the
  // byte_alias (what the gateway routes on); BYTE-1 only changed what the user reads.
  assert.deepEqual(opts.map((o) => o.value), ['byte-chat', 'byte-chat-2', 'byte-embed', 'byte-img'])
  // BYTE-1: the LABEL is now the readable upstream model id, not the opaque alias.
  assert.deepEqual(opts.map((o) => o.label), ['deepseek-chat', 'gpt-4o', 'text-embedding-3-large', 'dall-e-3'])
  // The hint carries the alias the value resolves to; non-chat options also tag the modality.
  const chat = opts.find((o) => o.value === 'byte-chat')!
  assert.equal(chat.chat, true)
  assert.equal(chat.label, 'deepseek-chat')
  assert.equal(chat.hint, 'byte-chat')
  const embed = opts.find((o) => o.value === 'byte-embed')!
  assert.equal(embed.chat, false)
  assert.equal(embed.label, 'text-embedding-3-large')
  assert.match(embed.hint, /embedding, not a chat model/)
  assert.match(embed.hint, /byte-embed/)
})

test('modelPickOptions falls back to the alias as the label when model_id is absent', () => {
  const opts = modelPickOptions([{ byte_alias: 'byte-only' }])
  assert.equal(opts[0].value, 'byte-only')
  assert.equal(opts[0].label, 'byte-only')
})
