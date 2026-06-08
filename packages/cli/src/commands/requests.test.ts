import assert from 'node:assert/strict'
import { test } from 'node:test'

import { extractRequests } from './requests'

// `bytevion requests` must accept BOTH shapes the /api/v1/requests route returns: the
// paginated { requests: [...] } object and the bare RequestOut[] array.

test('extractRequests reads the paginated { requests } shape', () => {
  const res = { total: 2, page: 1, limit: 25, requests: [{ id: 1 }, { id: 2 }] }
  assert.deepEqual(extractRequests(res).map((r) => r.id), [1, 2])
})

test('extractRequests reads the bare array shape', () => {
  const res = [{ id: 9 }, { id: 10 }]
  assert.deepEqual(extractRequests(res).map((r) => r.id), [9, 10])
})

test('extractRequests returns [] for an empty or unexpected payload', () => {
  assert.deepEqual(extractRequests({}), [])
  assert.deepEqual(extractRequests(null), [])
  assert.deepEqual(extractRequests({ requests: 'nope' }), [])
})
