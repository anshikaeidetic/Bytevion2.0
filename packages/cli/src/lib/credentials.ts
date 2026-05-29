import { chmodSync, readFileSync, renameSync, writeFileSync } from 'node:fs'

import { credentialsPath } from './paths'

interface CredEntry {
  token?: string
  byte_key?: string
}

type CredStore = Record<string, CredEntry>

function load(): CredStore {
  try {
    return JSON.parse(readFileSync(credentialsPath(), 'utf8')) as CredStore
  } catch {
    return {}
  }
}

function persist(store: CredStore): void {
  const path = credentialsPath()
  const tmp = `${path}.tmp`
  writeFileSync(tmp, JSON.stringify(store), { mode: 0o600 })
  renameSync(tmp, path)
  try {
    chmodSync(path, 0o600)
  } catch {
    // best effort on platforms without POSIX modes
  }
}

export function getToken(profile: string): string | undefined {
  return process.env.BYTE_TOKEN || load()[profile]?.token
}

export function setToken(profile: string, token: string): void {
  const store = load()
  store[profile] = { ...(store[profile] || {}), token }
  persist(store)
}

export function getByteKey(profile: string): string | undefined {
  return process.env.BYTE_API_KEY || load()[profile]?.byte_key
}

export function setByteKey(profile: string, key: string): void {
  const store = load()
  store[profile] = { ...(store[profile] || {}), byte_key: key }
  persist(store)
}

export function clearCredentials(profile: string): void {
  const store = load()
  delete store[profile]
  persist(store)
}
