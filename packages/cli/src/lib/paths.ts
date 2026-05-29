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
