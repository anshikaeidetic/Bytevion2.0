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

// The fully resolved view of the active profile, shared by `config`, `env --show`, and
// `whoami`. Static fields come from the profile + credentials; preset/mode are dynamic
// (a control-plane fetch), so the caller fills them in and they render "-" when absent.
export interface ProfileView {
  profile: string
  base_url: string
  dashboard_url: string
  org_id?: number
  org_name?: string
  email?: string
  key_suffix?: string
  preset?: string
  mode?: string
}

// Last 4 chars of an active-key identity (full secret or its stored 24-char prefix). Used
// so the profile view shows *which* key is active without printing the secret. Returns
// undefined when no key is configured.
export function keySuffix(keyOrPrefix?: string): string | undefined {
  if (!keyOrPrefix) return undefined
  return keyOrPrefix.slice(-4)
}

// Assemble the static half of the profile view. `keyOrPrefix` is the active key (or its
// stored prefix); `dynamic` carries the preset/mode the caller resolved from the API.
export function profileView(
  profile: string,
  keyOrPrefix?: string,
  dynamic: { preset?: string; mode?: string } = {},
): ProfileView {
  const p = getProfile(profile)
  return {
    profile,
    base_url: p.base_url || DEFAULT_BASE_URL,
    dashboard_url: p.dashboard_url || DEFAULT_DASHBOARD_URL,
    org_id: p.org_id,
    org_name: p.org_name,
    email: p.email,
    key_suffix: keySuffix(keyOrPrefix),
    preset: dynamic.preset,
    mode: dynamic.mode,
  }
}

// Render the profile view as aligned, human-readable lines (shared by `config`, `env`,
// `whoami`). Pure formatting: no I/O, no color, so it is trivially testable.
export function formatProfileView(view: ProfileView): string {
  const org = view.org_name ? `${view.org_name}${view.org_id !== undefined ? ` (id ${view.org_id})` : ''}` : '-'
  const lines: Array<[string, string]> = [
    ['Profile', view.profile],
    ['Email', view.email ?? '-'],
    ['Org', org],
    ['API', view.base_url],
    ['Dashboard', view.dashboard_url],
    ['Active key', view.key_suffix ? `…${view.key_suffix}` : '-'],
    ['Preset', view.preset ?? '-'],
    ['Mode', view.mode ?? '-'],
  ]
  const width = Math.max(...lines.map(([k]) => k.length))
  return lines.map(([k, v]) => `${(k + ':').padEnd(width + 2)}${v}`).join('\n')
}
