import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { test } from 'node:test'

import { deriveScope, workspaceId } from './scope'

function sha16(s: string): string {
  return createHash('sha256').update(s, 'utf8').digest('hex').slice(0, 16)
}

test('workspaceId hashes the git remote URL when one is supplied', () => {
  const remote = 'https://github.com/acme/widgets.git'
  assert.equal(workspaceId('/any/cwd', remote), sha16(remote))
})

test('workspaceId falls back to the cwd when there is no remote', () => {
  // An explicit empty remote forces the cwd fallback without touching real git.
  assert.equal(workspaceId('/home/dev/project', ''), sha16('/home/dev/project'))
})

test('the same remote maps to one workspace id regardless of cwd', () => {
  const remote = 'git@github.com:acme/widgets.git'
  assert.equal(workspaceId('/path/a', remote), workspaceId('/path/b', remote))
})

test('different cwds without a remote map to different workspace ids', () => {
  assert.notEqual(workspaceId('/path/a', ''), workspaceId('/path/b', ''))
})

test('workspace ids are 16 lowercase hex chars', () => {
  const id = workspaceId('/some/path', '')
  assert.match(id, /^[0-9a-f]{16}$/)
})

test('deriveScope returns {tool, workspace} stamped with the tool id', () => {
  const remote = 'https://github.com/acme/widgets.git'
  const scope = deriveScope('claude-code', '/any', remote)
  assert.deepEqual(scope, { tool: 'claude-code', workspace: sha16(remote) })
})
