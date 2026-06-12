import assert from 'node:assert/strict'
import { test } from 'node:test'

import { describeMcpTestFailure } from './test'
import { byteErrorFromResponse } from '../../lib/errors'

// C17: the gateway's MCP test endpoint no longer flattens every failure to one bare 400
// code. It answers with a structured {code, detail} body — 502 when the server was
// unreachable, 400 when a reachable server failed the protocol. The CLI must surface
// BOTH fields, and still render sanely against an old server that sent a bare string.

test('structured 502 unreachable body renders the code AND the transport reason', () => {
  const err = byteErrorFromResponse(
    { detail: { code: 'BYTE_MCP_UNREACHABLE', detail: 'All connection attempts failed' } },
    502,
    'Bad Gateway',
  )
  assert.equal(err.code, 'BYTE_MCP_UNREACHABLE')
  assert.equal(err.message, 'All connection attempts failed')
  assert.equal(err.exit, 6)
  const line = describeMcpTestFailure(3, err)
  assert.match(line, /MCP server 3 test failed/)
  assert.match(line, /BYTE_MCP_UNREACHABLE/)
  assert.match(line, /All connection attempts failed/)
})

test('structured 400 protocol failure renders the server reason', () => {
  const err = byteErrorFromResponse(
    { detail: { code: 'BYTE_MCP_RPC_ERROR', detail: '{"code": -32600, "message": "invalid request"}' } },
    400,
    'Bad Request',
  )
  assert.equal(err.code, 'BYTE_MCP_RPC_ERROR')
  assert.match(describeMcpTestFailure(9, err), /BYTE_MCP_RPC_ERROR — .*invalid request/)
})

test('old servers (bare code-string detail) still render the code, exactly once', () => {
  const err = byteErrorFromResponse({ detail: 'BYTE_MCP_REQUEST_FAILED' }, 400, 'Bad Request')
  assert.equal(err.code, 'BYTE_MCP_REQUEST_FAILED')
  const line = describeMcpTestFailure(7, err)
  assert.equal(line, 'MCP server 7 test failed: BYTE_MCP_REQUEST_FAILED')
})

test('structured detail with an empty reason falls back to the code alone', () => {
  const err = byteErrorFromResponse({ detail: { code: 'BYTE_MCP_TEST_FAILED', detail: '' } }, 400, 'Bad Request')
  assert.equal(err.code, 'BYTE_MCP_TEST_FAILED')
  assert.equal(describeMcpTestFailure(1, err), 'MCP server 1 test failed: BYTE_MCP_TEST_FAILED')
})

test('an array detail (FastAPI validation) is NOT mistaken for the structured shape', () => {
  const err = byteErrorFromResponse({ detail: [{ type: 'value_error' }] }, 422, 'Unprocessable Entity')
  assert.equal(err.code, 'BYTE_HTTP_ERROR')
})
