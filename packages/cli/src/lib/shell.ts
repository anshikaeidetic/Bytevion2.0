export type Shell = 'bash' | 'zsh' | 'fish' | 'powershell' | 'cmd'

export function detectShell(override?: string): Shell {
  if (override) return override as Shell
  return process.platform === 'win32' ? 'powershell' : 'bash'
}

export function formatEnv(shell: Shell, key: string, value: string): string {
  switch (shell) {
    case 'fish':
      return `set -x ${key} "${value}"`
    case 'powershell':
      return `$env:${key} = "${value}"`
    case 'cmd':
      return `set ${key}=${value}`
    default:
      return `export ${key}="${value}"`
  }
}

export function formatEnvBlock(shell: Shell, vars: Array<[string, string]>): string {
  return vars.map(([k, v]) => formatEnv(shell, k, v)).join('\n')
}
