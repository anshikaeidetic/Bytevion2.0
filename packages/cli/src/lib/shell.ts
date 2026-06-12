export type Shell = 'bash' | 'zsh' | 'fish' | 'powershell' | 'cmd'

export function detectShell(override?: string): Shell {
  if (override) return override as Shell
  return process.platform === 'win32' ? 'powershell' : 'bash'
}

// BV-039: `eval "$(byte env)"` is documented, and the base-url folded into these values is
// operator-controlled (a flag / saved profile / env var a user can mistype or be tricked into
// pasting). The old formatter wrapped every value in DOUBLE quotes with ZERO escaping, so a
// value like `https://x/v1"; rm -rf ~ #` or one containing `$(...)`/backticks broke out of the
// quoting and EXECUTED on eval. Each branch below now quotes safely for its target shell and
// rejects control characters (newlines/NUL/etc.) outright, since no shell quoting can make a
// raw newline inside an export safe and a control char in an env value is never legitimate here.

// Raised when a value carries a character no shell quoting can neutralize (control chars). The
// caller (integrate/env) surfaces this rather than emitting an exploitable line.
export class UnsafeEnvValueError extends Error {
  readonly code = 'BYTE_ENV_VALUE_UNSAFE'
  constructor(public readonly key: string, message: string) {
    super(message)
    this.name = 'UnsafeEnvValueError'
  }
}

// Control characters (C0 set incl. NUL/newline/carriage-return/tab, and DEL) cannot be safely
// embedded in a single-line shell export regardless of quoting style, so we refuse them. A
// legitimate base-url / api key never contains these. Expressed with explicit \x escapes so the
// source carries no raw control bytes.
const CONTROL_CHARS = /[\x00-\x1f\x7f]/

function assertNoControlChars(key: string, value: string): void {
  if (CONTROL_CHARS.test(value)) {
    throw new UnsafeEnvValueError(key, `Refusing to emit ${key}: value contains a control character (newline/NUL/etc.).`)
  }
}

// POSIX (bash/zsh) and fish single-quoting: inside single quotes EVERYTHING is literal, so the
// only character needing care is the single quote itself. The standard idiom closes the quote,
// emits an escaped quote, and reopens: ' -> '\'' . Nothing inside can be interpreted by the
// shell, which is exactly what defeats `$(...)`, backticks, `;`, `#`, and stray `"`.
function singleQuotePosix(value: string): string {
  return `'${value.replace(/'/g, `'\\''`)}'`
}

// PowerShell single-quoting: inside single quotes only the single quote is special, and it is
// escaped by doubling it (`''`). No `$`/backtick expansion happens inside single quotes, so a
// crafted base-url cannot inject a subexpression or command.
function singleQuotePowerShell(value: string): string {
  return `'${value.replace(/'/g, `''`)}'`
}

export function formatEnv(shell: Shell, key: string, value: string): string {
  assertNoControlChars(key, value)
  switch (shell) {
    case 'fish':
      return `set -x ${key} ${singleQuotePosix(value)}`
    case 'powershell':
      return `$env:${key} = ${singleQuotePowerShell(value)}`
    case 'cmd':
      // cmd.exe has no robust quoting for `set`; a literal value with no special chars is the
      // safe, common case. We reject the metacharacters cmd would interpret (`%` variable
      // expansion, redirection/pipe/`&` chaining, `^` escape, and quotes) so a crafted value
      // can never extend the command. Plain URLs/keys pass through unchanged.
      if (/[%&|<>^"]/.test(value)) {
        throw new UnsafeEnvValueError(key, `Refusing to emit ${key} for cmd: value contains a cmd metacharacter (% & | < > ^ ").`)
      }
      return `set ${key}=${value}`
    default:
      return `export ${key}=${singleQuotePosix(value)}`
  }
}

export function formatEnvBlock(shell: Shell, vars: Array<[string, string]>): string {
  return vars.map(([k, v]) => formatEnv(shell, k, v)).join('\n')
}

// --- managed profile block -------------------------------------------------------------
// One marker-fenced block per profile file, owned by Byte: writes are idempotent (the block
// is replaced in place), disconnect strips exactly the fenced region, and user content
// outside the fence is never touched.

export const MANAGED_BLOCK_BEGIN = '# >>> byte managed env >>>'
export const MANAGED_BLOCK_END = '# <<< byte managed env <<<'

import { homedir } from 'node:os'
import { join } from 'node:path'

// The interactive-profile file the managed block lands in. cmd has no profile file; a
// caller should fall back to printed instructions there.
export function profilePathFor(shell: Shell): string | undefined {
  switch (shell) {
    case 'zsh':
      return join(homedir(), '.zshrc')
    case 'fish':
      return join(homedir(), '.config', 'fish', 'config.fish')
    case 'powershell':
      return join(homedir(), 'Documents', 'PowerShell', 'Microsoft.PowerShell_profile.ps1')
    case 'cmd':
      return undefined
    default:
      return join(homedir(), '.bashrc')
  }
}

export function stripManagedBlock(contents: string): string {
  const begin = contents.indexOf(MANAGED_BLOCK_BEGIN)
  if (begin === -1) return contents
  const end = contents.indexOf(MANAGED_BLOCK_END, begin)
  if (end === -1) return contents
  const after = end + MANAGED_BLOCK_END.length
  const tail = contents.slice(after).replace(/^\r?\n/, '')
  const head = contents.slice(0, begin).replace(/\r?\n$/, '')
  return head && tail ? `${head}\n${tail}` : head + tail
}

export function upsertManagedBlock(contents: string, shell: Shell, vars: Array<[string, string]>): string {
  const block = `${MANAGED_BLOCK_BEGIN}\n${formatEnvBlock(shell, vars)}\n${MANAGED_BLOCK_END}`
  const without = stripManagedBlock(contents ?? '')
  if (!without.trim()) return `${block}\n`
  return `${without.replace(/\r?\n$/, '')}\n\n${block}\n`
}
