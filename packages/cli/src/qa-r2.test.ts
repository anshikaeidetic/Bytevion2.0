import assert from 'node:assert/strict'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { afterEach, beforeEach, test } from 'node:test'

import { profileView } from './lib/config'
import { inPrimaryCell, inPrimaryFlag } from './commands/providers/show'

// Round-2 QA campaign regression tests (CLI findings).
//
// P0-A   `providers show <id>` could not tell the user whether a model is usable under their
//        active key. A Byte key is org-scoped (no model allowlist), so the In primary cell is
//        purely (model org-enabled?, active-key live?) -> yes/no/-, tested via the pure mapping.
// P1-02  `config` / `env` showed the stored profile base_url instead of the base the client
//        actually resolves from --base-url / BYTE_BASE_URL. profileView now honors an override.

// ======================================================================================
// P0-A: the In primary cell maps (model.enabled, key state) deterministically. A configured,
// live key serves an enabled model ("yes") but not a disabled one ("no"); a revoked/expired
// (configured-but-not-active) key serves nothing ("no"); no key at all is "-".
// ======================================================================================

test('P0-A: configured + active key -> enabled model "yes", disabled model "no"', () => {
  const live = { configured: true, active: true }
  assert.equal(inPrimaryCell(true, live), 'yes')
  assert.equal(inPrimaryCell(false, live), 'no')
})

test('P0-A: revoked/expired (configured, not active) key -> "no" even for an enabled model', () => {
  const dead = { configured: true, active: false }
  assert.equal(inPrimaryCell(true, dead), 'no')
  assert.equal(inPrimaryCell(false, dead), 'no')
})

test('P0-A: no key configured -> "-" regardless of the model enabled flag', () => {
  const none = { configured: false, active: false }
  assert.equal(inPrimaryCell(true, none), '-')
  assert.equal(inPrimaryCell(false, none), '-')
})

test('P0-A: the --json flag is a strict superset of the cell (boolean, or null for no key)', () => {
  // null mirrors the "-" cell; true/false mirror "yes"/"no", so a machine consumer gets the
  // same answer without re-deriving it.
  assert.equal(inPrimaryFlag(true, { configured: true, active: true }), true)
  assert.equal(inPrimaryFlag(false, { configured: true, active: true }), false)
  assert.equal(inPrimaryFlag(true, { configured: true, active: false }), false)
  assert.equal(inPrimaryFlag(true, { configured: false, active: false }), null)
  assert.equal(inPrimaryFlag(false, { configured: false, active: false }), null)
})

// ======================================================================================
// P1-02: profileView must display the resolved base URL (the one the HTTP client uses) when
// the caller passes an override, and fall back to the stored/default base otherwise.
// ======================================================================================

const savedEnv: Record<string, string | undefined> = {}
let home: string

function setEnv(k: string, v: string | undefined): void {
  if (!(k in savedEnv)) savedEnv[k] = process.env[k]
  if (v === undefined) delete process.env[k]
  else process.env[k] = v
}

beforeEach(() => {
  home = mkdtempSync(path.join(tmpdir(), 'byte-qa2-'))
  setEnv('BYTE_HOME', home)
  setEnv('BYTE_NO_MENU', '1')
  setEnv('BYTE_TOKEN', undefined)
  setEnv('BYTE_API_KEY', undefined)
  setEnv('BYTE_BASE_URL', undefined)
  // A profile whose stored base differs from any override, so the two sources are distinguishable.
  writeFileSync(
    path.join(home, 'config.json'),
    JSON.stringify({
      version: 1,
      current_profile: 'default',
      profiles: { default: { base_url: 'https://stored.example.test', dashboard_url: 'https://dash.example.test' } },
    }),
  )
})

afterEach(() => {
  rmSync(home, { recursive: true, force: true })
  for (const [k, v] of Object.entries(savedEnv)) {
    if (v === undefined) delete process.env[k]
    else process.env[k] = v
  }
  for (const k of Object.keys(savedEnv)) delete savedEnv[k]
})

test('P1-02: profileView honors the base_url override (the resolved client base wins)', () => {
  const view = profileView('default', undefined, {}, { base_url: 'http://127.0.0.1:8151' })
  assert.equal(view.base_url, 'http://127.0.0.1:8151')
  // The dashboard is untouched by a base-only override: it still reflects the stored profile.
  assert.equal(view.dashboard_url, 'https://dash.example.test')
})

test('P1-02: profileView falls back to the stored base when no override is given', () => {
  // No override -> the displayed base is exactly today's stored value (the override equals the
  // stored value via baseUrlFrom when BYTE_BASE_URL is unset, so this stays consistent).
  const view = profileView('default', undefined, {})
  assert.equal(view.base_url, 'https://stored.example.test')
})

test('P1-02: an empty/undefined override does not blank the base (falls back to stored)', () => {
  const view = profileView('default', undefined, {}, { base_url: undefined })
  assert.equal(view.base_url, 'https://stored.example.test')
})
