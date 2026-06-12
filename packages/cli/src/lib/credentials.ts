import { chmodSync, readFileSync, renameSync, writeFileSync } from 'node:fs'

import { backupCorruptFile } from './config'
import { credentialsPath } from './paths'

interface CredEntry {
  token?: string
  byte_key?: string
  // Stored prefix of the active byte_key (e.g. the first dozen chars). Recorded alongside
  // the key so commands that only have the prefix (config view, `keys list` Primary marker)
  // can identify the active key without ever holding the full secret. Best-effort: absent
  // for older entries and when the key was injected via BYTE_API_KEY.
  byte_key_prefix?: string
  // Epoch ms at which the stored CLI token expires, when the server reported it on
  // approval/refresh. Optional and best-effort: absent for older entries and for tokens
  // injected via BYTE_TOKEN, in which case no expiry nudge is shown.
  token_expires_at?: number
}

type CredStore = Record<string, CredEntry>

function load(): CredStore {
  const path = credentialsPath()
  let raw: string
  try {
    raw = readFileSync(path, 'utf8')
  } catch {
    // No credentials file yet (signed out / first run) is the normal empty case.
    return {}
  }
  try {
    const data = JSON.parse(raw) as CredStore
    if (!data || typeof data !== 'object') {
      backupCorruptFile(path, 'credentials')
      return {}
    }
    return data
  } catch {
    // A present-but-unparseable credentials file is quarantined (never clobbered) so the user
    // can recover it; persist() then writes a fresh store via temp-file + atomic rename.
    backupCorruptFile(path, 'credentials')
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

export function getProfileByteKey(profile: string): string | undefined {
  return load()[profile]?.byte_key
}

// A shell exporting a stale BYTE_API_KEY (a managed env block written before a key rotation
// or a server-side reset) silently outvotes a fresh login; wiring flows surface and repair it.
export function byteKeyMismatch(profile: string): { env: string; stored: string } | undefined {
  const env = process.env.BYTE_API_KEY
  const stored = load()[profile]?.byte_key
  return env && stored && env !== stored ? { env, stored } : undefined
}

// Non-secret identity for a Byte key: the first 24 chars, matching the server's stored
// `key_prefix` (`byte_sk_live_` boilerplate + 11 chars of the random tail). 24 is exactly
// what `keys list` returns per row, so the active key can be matched to its listing row
// without ever holding or printing the full secret.
export function keyPrefix(key: string): string {
  return key.slice(0, 24)
}

// The active key's prefix for this profile. Prefers the live env/stored key (derived) and
// falls back to a previously recorded byte_key_prefix when only the prefix was kept.
export function getByteKeyPrefix(profile: string): string | undefined {
  const key = getByteKey(profile)
  if (key) return keyPrefix(key)
  return load()[profile]?.byte_key_prefix
}

// Persist the active key (and its derived prefix). When a prefix is supplied explicitly it
// wins, so `keys use` can record the prefix from a listing even if it lacks the full secret.
export function setByteKey(profile: string, key: string, prefix?: string): void {
  const store = load()
  store[profile] = { ...(store[profile] || {}), byte_key: key, byte_key_prefix: prefix ?? keyPrefix(key) }
  persist(store)
}

export function clearCredentials(profile: string): void {
  const store = load()
  delete store[profile]
  persist(store)
}
