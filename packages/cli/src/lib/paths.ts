import { mkdirSync } from 'node:fs'
import { homedir } from 'node:os'
import { join } from 'node:path'

export function byteDir(): string {
  const dir = process.env.BYTE_HOME || join(homedir(), '.byte')
  mkdirSync(dir, { recursive: true, mode: 0o700 })
  return dir
}

export function configPath(): string {
  return join(byteDir(), 'config.json')
}

export function credentialsPath(): string {
  return join(byteDir(), 'credentials.json')
}

function xdgConfigHome(): string {
  return process.env.XDG_CONFIG_HOME || join(homedir(), '.config')
}

// Canonical config locations for the coding agents Byte auto-wires. Centralised here so
// detection (detect.ts) and the writers (integrations.ts) never disagree on a path.
export function codexConfigPath(): string {
  return join(process.env.CODEX_HOME || join(homedir(), '.codex'), 'config.toml')
}

export function zedSettingsPath(): string {
  return join(xdgConfigHome(), 'zed', 'settings.json')
}
