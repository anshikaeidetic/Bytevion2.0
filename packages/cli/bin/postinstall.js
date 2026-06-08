#!/usr/bin/env node
// Friendly, best-effort post-install notice. It must NEVER fail or block the install,
// so everything is wrapped and falls back to plain output. Its only job is to tell the
// user how to start — and to warn when another program named `byte` already owns that
// name on the PATH (a common clash with a stale Python `byte.exe`), pointing them at the
// collision-proof `bytevion` command, which is the same CLI.

function colors() {
  try {
    return require('picocolors')
  } catch {
    const id = (s) => s
    return { cyan: id, bold: id, dim: id, yellow: id }
  }
}

// On Windows, return the path of a `byte.exe` that shadows our `byte.cmd` shim, if any.
// Our npm shim is always `.cmd`/`.ps1`, never `.exe`, so a first-hit `.exe` means another
// tool wins when the user types `byte`.
function shadowingExe() {
  if (process.platform !== 'win32') return null
  try {
    const { execFileSync } = require('node:child_process')
    const out = execFileSync('where', ['byte'], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] })
    const first = out
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean)[0]
    return first && first.toLowerCase().endsWith('.exe') ? first : null
  } catch {
    return null
  }
}

try {
  // Skip the banner in CI / non-interactive installs to keep logs clean.
  if (process.env.CI || process.env.BYTE_NO_POSTINSTALL === '1') process.exit(0)

  const c = colors()
  const mark = `${c.dim('>')}${c.bold(c.cyan('b'))}${c.dim('_')}`
  const lines = ['']
  lines.push(`  ${mark}  ${c.bold('Byte')} is installed.`)
  lines.push(`  ${c.dim('Get started:')}  ${c.cyan('bytevion login')}  ${c.dim('then')}  ${c.cyan('bytevion setup')}`)

  const shadow = shadowingExe()
  if (shadow) {
    lines.push('')
    lines.push(`  ${c.yellow('!')} ${c.dim('Another program already owns')} ${c.bold('byte')} ${c.dim('on your PATH:')}`)
    lines.push(`      ${c.dim(shadow)}`)
    lines.push(`  ${c.dim('Use the')} ${c.cyan('bytevion')} ${c.dim('command instead — it is the same CLI:')}  ${c.cyan('bytevion login')}`)
  } else {
    lines.push(`  ${c.dim('(If')} ${c.cyan('byte')} ${c.dim('is taken by another tool, the')} ${c.cyan('bytevion')} ${c.dim('command works too.)')}`)
  }
  lines.push('')
  process.stdout.write(lines.join('\n') + '\n')
} catch {
  // Never let a notice break an install.
}
