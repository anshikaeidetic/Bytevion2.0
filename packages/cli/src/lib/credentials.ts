import { chmodSync, readFileSync, renameSync, writeFileSync } from 'node:fs'

import { credentialsPath } from './paths'

interface CredEntry {
  token?: string
  byte_key?: string
  // Epoch ms at which the stored CLI token expires, when the server reported it on
  // approval/refresh. Optional and best-effort: absent for older entries and for tokens
  // injected via BYTE_TOKEN, in which case no expiry nudge is shown.
  token_expires_at?: number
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

// Persist a CLI token, optionally with its expiry (epoch ms). When expiresAt is omitted
// any previously stored expiry is cleared so a renewed token never inherits a stale one.
export function setToken(profile: string, token: string, expiresAt?: number): void {
  const store = load()
  const entry: CredEntry = { ...(store[profile] || {}), token }
  if (expiresAt !== undefined) entry.token_expires_at = expiresAt
  else delete entry.token_expires_at
  store[profile] = entry
  persist(store)
}

// Expiry (epoch ms) of the stored token, or undefined when unknown. Returns undefined
// while BYTE_TOKEN is set: that env token governs and has no locally tracked lifetime.
export function getTokenExpiry(profile: string): number | undefined {
  if (process.env.BYTE_TOKEN) return undefined
  const value = load()[profile]?.token_expires_at
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined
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
