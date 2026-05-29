import { readFileSync, renameSync, writeFileSync } from 'node:fs'

import { configPath } from './paths'

// Production serves the dashboard, control plane (/api/v1) and gateway (/v1)
// from a single host. api.bytevion.com is not provisioned, so default to the
// live host; override per-profile with --base-url or BYTE_BASE_URL.
export const DEFAULT_BASE_URL = 'https://admin.bytevion.com'
export const DEFAULT_DASHBOARD_URL = 'https://admin.bytevion.com'

export interface Profile {
  base_url: string
  dashboard_url: string
  org_id?: number
  org_name?: string
  email?: string
  byte_key_prefix?: string
}

export interface ByteConfig {
  version: number
  current_profile: string
  profiles: Record<string, Profile>
}

function blankProfile(): Profile {
  return { base_url: DEFAULT_BASE_URL, dashboard_url: DEFAULT_DASHBOARD_URL }
}

function blankConfig(): ByteConfig {
  return { version: 1, current_profile: 'default', profiles: { default: blankProfile() } }
}

export function loadConfig(): ByteConfig {
  try {
    const data = JSON.parse(readFileSync(configPath(), 'utf8')) as ByteConfig
    if (!data || typeof data !== 'object' || !data.profiles) return blankConfig()
    return data
  } catch {
    return blankConfig()
  }
}

export function saveConfig(cfg: ByteConfig): void {
  const path = configPath()
  const tmp = `${path}.tmp`
  writeFileSync(tmp, `${JSON.stringify(cfg, null, 2)}\n`, { mode: 0o600 })
  renameSync(tmp, path)
}

export function profileName(override?: string): string {
  return override || process.env.BYTE_PROFILE || loadConfig().current_profile || 'default'
}

export function getProfile(name?: string): Profile {
  const cfg = loadConfig()
  const key = name || cfg.current_profile || 'default'
  return cfg.profiles[key] || blankProfile()
}

export function setProfile(name: string, patch: Partial<Profile>): void {
  const cfg = loadConfig()
  cfg.profiles[name] = { ...(cfg.profiles[name] || blankProfile()), ...patch }
  cfg.current_profile = name
  saveConfig(cfg)
}
