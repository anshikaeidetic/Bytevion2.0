import assert from 'node:assert/strict'
import { test } from 'node:test'

import { detectShell, formatEnv, formatEnvBlock, UnsafeEnvValueError } from './shell'

// ==========================================================================================
// BV-039: `eval "$(byte env)"` is documented, and the base-url folded into these values is
// operator-controlled. The OLD formatter double-quoted with ZERO escaping, so a crafted base-url
// executed on eval. These tests prove each shell branch now QUOTES SAFELY (the payload survives
// as literal data, never as a command) and rejects control characters outright.
// ==========================================================================================

// The canonical injection payloads from the report + the classic shell-metachar set. Each MUST
// end up as inert literal text inside the emitted line, not an executable construct.
const COMMAND_SUB = 'https://x/v1"; rm -rf ~ #'
const DOLLAR_SUB = 'https://x/$(id)/v1'
const BACKTICK = 'https://x/`id`/v1'

test('detectShell honors an explicit override and defaults by platform', () => {
  assert.equal(detectShell('fish'), 'fish')
  assert.equal(detectShell('cmd'), 'cmd')
  // No override: platform default (bash off-Windows, powershell on win32). Assert it is one of
  // the two valid defaults without pinning the test host's OS.
  assert.ok(['bash', 'powershell'].includes(detectShell()))
})

// ---- POSIX (bash/zsh) ---------------------------------------------------------------------

test('bash: a command-substitution / break-out payload is single-quoted as literal data', () => {
  const line = formatEnv('bash', 'OPENAI_BASE_URL', COMMAND_SUB)
  // Single-quoted, not double-quoted: the whole value is wrapped in '...' so the shell treats it
  // literally. There must be NO unescaped double-quote that could close an opening one, and the
  // dangerous `; rm -rf ~` must sit INSIDE the single quotes (inert).
  assert.equal(line, `export OPENAI_BASE_URL='https://x/v1"; rm -rf ~ #'`)
  // The value is fully enclosed in single quotes: it opens with =' and ends with the closing '.
  assert.match(line, /='.*'$/)
  // There is exactly one double-quote and it lives INSIDE the single quotes (inert), so nothing
  // can close an opening double-quote and start a command.
  assert.equal((line.match(/"/g) ?? []).length, 1)
})

test("bash: an embedded single quote is escaped with the '\\'' idiom (no break-out)", () => {
  // The one character single-quoting must handle. ' -> '\'' closes, escapes a literal quote, reopens.
  const line = formatEnv('bash', 'K', `a'b`)
  assert.equal(line, `export K='a'\\''b'`)
  // Re-quoting must be balanced: stripping the export prefix leaves a value that is a valid
  // concatenation of single-quoted segments + escaped quotes (no dangling quote).
  assert.ok(line.startsWith(`export K=`))
})

test('bash: $(...) and backticks are inert inside single quotes', () => {
  assert.equal(formatEnv('bash', 'K', DOLLAR_SUB), `export K='https://x/$(id)/v1'`)
  assert.equal(formatEnv('bash', 'K', BACKTICK), `export K='https://x/\`id\`/v1'`)
})

test('zsh uses the same POSIX single-quoting as bash', () => {
  assert.equal(formatEnv('zsh', 'K', COMMAND_SUB), `export K='https://x/v1"; rm -rf ~ #'`)
})

// ---- fish ---------------------------------------------------------------------------------

test('fish: set -x value is single-quoted (no double-quote break-out)', () => {
  assert.equal(formatEnv('fish', 'K', COMMAND_SUB), `set -x K 'https://x/v1"; rm -rf ~ #'`)
  // fish does command sub inside double quotes via (...) ; single quotes make it literal.
  assert.equal(formatEnv('fish', 'K', 'https://x/(id)/v1'), `set -x K 'https://x/(id)/v1'`)
})

test("fish: embedded single quote uses the POSIX '\\'' escape", () => {
  assert.equal(formatEnv('fish', 'K', `a'b`), `set -x K 'a'\\''b'`)
})

// ---- PowerShell ---------------------------------------------------------------------------

test('powershell: value is single-quoted so $(...) / $var never expand', () => {
  // In PowerShell, single quotes are literal; only $ inside DOUBLE quotes expands. A crafted
  // `$(...)` therefore cannot execute.
  assert.equal(formatEnv('powershell', 'K', 'https://x/$(Get-Date)/v1'), `$env:K = 'https://x/$(Get-Date)/v1'`)
})

test("powershell: embedded single quote is escaped by doubling ('')", () => {
  assert.equal(formatEnv('powershell', 'K', `a'b`), `$env:K = 'a''b'`)
})

// ---- cmd ----------------------------------------------------------------------------------

test('cmd: a plain URL/key passes through unchanged', () => {
  assert.equal(formatEnv('cmd', 'K', 'https://gw.example.test/v1'), 'set K=https://gw.example.test/v1')
})

test('cmd: a value with a cmd metacharacter is REJECTED (cannot be safely quoted for set)', () => {
  // %VAR% expansion, &|<> chaining/redirection, ^ escape, and " all let a crafted value extend
  // the command. cmd has no robust quoting for `set`, so we refuse rather than emit a foot-gun.
  for (const v of ['a&calc', 'a|b', 'a>b', 'a<b', 'a^b', 'a%PATH%b', 'a"b']) {
    assert.throws(() => formatEnv('cmd', 'K', v), UnsafeEnvValueError, `expected reject for ${JSON.stringify(v)}`)
  }
})

// ---- control characters (every shell) -----------------------------------------------------

test('control characters (newline / CR / NUL / tab) are rejected for every shell', () => {
  const shells = ['bash', 'zsh', 'fish', 'powershell', 'cmd'] as const
  // A raw newline in particular cannot be made safe inside a single-line export by ANY quoting.
  // Build the control-char set via fromCharCode so the SOURCE stays pure ASCII (no raw
  // NUL/DEL bytes in the file); the runtime values are the real control chars to reject.
  const controls = ['\n', '\r', String.fromCharCode(0), '\t', String.fromCharCode(0x7f)]
  for (const ch of controls) {
    for (const shell of shells) {
      assert.throws(
        () => formatEnv(shell, 'OPENAI_BASE_URL', `https://x/v1${ch}rm -rf ~`),
        (err: unknown) => err instanceof UnsafeEnvValueError && err.code === 'BYTE_ENV_VALUE_UNSAFE',
        `expected control-char reject for ${shell}`,
      )
    }
  }
})

test('UnsafeEnvValueError carries the offending key and a stable code', () => {
  try {
    formatEnv('bash', 'OPENAI_BASE_URL', 'a\nb')
    assert.fail('should have thrown')
  } catch (err) {
    assert.ok(err instanceof UnsafeEnvValueError)
    assert.equal(err.code, 'BYTE_ENV_VALUE_UNSAFE')
    assert.equal(err.key, 'OPENAI_BASE_URL')
  }
})

// ---- formatEnvBlock -----------------------------------------------------------------------

test('formatEnvBlock joins safe lines and propagates a reject from any value', () => {
  const block = formatEnvBlock('bash', [
    ['OPENAI_API_KEY', 'byte_sk_live_abc'],
    ['OPENAI_BASE_URL', 'https://gw.example.test/v1'],
  ])
  assert.equal(block, `export OPENAI_API_KEY='byte_sk_live_abc'\nexport OPENAI_BASE_URL='https://gw.example.test/v1'`)
  // One bad value fails the whole block (never silently drop the line, never emit the safe ones
  // alongside an exploitable one).
  assert.throws(
    () => formatEnvBlock('bash', [['A', 'ok'], ['B', 'bad\nvalue']]),
    UnsafeEnvValueError,
  )
})

// ==========================================================================================
// Managed profile block: idempotent upsert (one fenced region, replaced in place), exact
// strip (user content outside the fence untouched), and a stable profile path per shell.
// ==========================================================================================

test('upsertManagedBlock appends one fenced block and is idempotent', async () => {
  const { upsertManagedBlock, stripManagedBlock, MANAGED_BLOCK_BEGIN } = await import('./shell')
  const base = '# my profile\nalias ll="ls -la"\n'
  const once = upsertManagedBlock(base, 'bash', [['BYTE_API_KEY', 'byte_sk_live_X']])
  assert.ok(once.includes(MANAGED_BLOCK_BEGIN))
  assert.ok(once.includes(`export BYTE_API_KEY='byte_sk_live_X'`))
  const twice = upsertManagedBlock(once, 'bash', [['BYTE_API_KEY', 'byte_sk_live_Y']])
  assert.equal(twice.split(MANAGED_BLOCK_BEGIN).length, 2, 'exactly one fenced block after re-write')
  assert.ok(twice.includes('byte_sk_live_Y') && !twice.includes('byte_sk_live_X'), 'replaced in place')
  const stripped = stripManagedBlock(twice)
  assert.ok(stripped.includes('alias ll'), 'user content survives')
  assert.ok(!stripped.includes('BYTE_API_KEY'), 'byte block fully removed')
})

test('upsertManagedBlock on an empty profile yields just the block', async () => {
  const { upsertManagedBlock, stripManagedBlock } = await import('./shell')
  const only = upsertManagedBlock('', 'powershell', [['BYTE_API_KEY', 'k']])
  assert.ok(only.startsWith('# >>> byte managed env >>>'))
  assert.ok(only.includes(`$env:BYTE_API_KEY = 'k'`))
  assert.equal(stripManagedBlock(only).trim(), '')
})

test('profilePathFor maps shells to their interactive profile (cmd has none)', async () => {
  const { profilePathFor } = await import('./shell')
  assert.ok(profilePathFor('bash')!.endsWith('.bashrc'))
  assert.ok(profilePathFor('zsh')!.endsWith('.zshrc'))
  assert.ok(profilePathFor('fish')!.endsWith('config.fish'))
  assert.ok(profilePathFor('powershell')!.endsWith('Microsoft.PowerShell_profile.ps1'))
  assert.equal(profilePathFor('cmd'), undefined)
})
