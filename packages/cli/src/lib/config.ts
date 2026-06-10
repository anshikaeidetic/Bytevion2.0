import { existsSync, readFileSync, renameSync, writeFileSync } from 'node:fs'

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

// A plain (non-null, non-array) object. Used to validate that `profiles` is a real namespace
// of profile objects and not a truthy scalar the rest of the code would then index by
// character position (BV-049: `{profiles:'WRONG'}` otherwise yields phantom "0","1",… profiles,
// and `{profiles:42}` yields an empty/garbage namespace).
function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

// True only when `profiles` is a plain object AND every value in it is itself a plain (non-array)
// object. A single bad entry (a string, number, or array masquerading as a profile) fails the
// whole map so it is quarantined rather than silently producing a corrupt profile.
export function isValidProfiles(profiles: unknown): profiles is Record<string, Profile> {
  if (!isPlainObject(profiles)) return false
  for (const value of Object.values(profiles)) {
    if (!isPlainObject(value)) return false
  }
  return true
}

// Side-channel a corrupt config out of the way before the caller falls back to defaults, so a
// later saveConfig never silently overwrites a file the user might still want to recover. The
// original is renamed to `<path>.corrupt-<ISO-ts>` (best-effort: a rename failure must not
// crash the CLI) and a one-line warning is printed to stderr. Returns true when a file was
// present to quarantine. Shared by loadConfig and the credentials loader's twin.
export function backupCorruptFile(path: string, kind: string): boolean {
  if (!existsSync(path)) return false
  try {
    const dest = `${path}.corrupt-${new Date().toISOString().replace(/[:.]/g, '-')}`
    renameSync(path, dest)
    process.stderr.write(`Warning: ${kind} at ${path} was unreadable; moved it to ${dest} and started fresh.\n`)
  } catch {
    // Could not move it (locked/permission). Leave it in place; we still fall back to
    // defaults, and saveConfig writes via a temp file + atomic rename, so we never read the
    // bad bytes again this run; the next successful save replaces it.
    process.stderr.write(`Warning: ${kind} at ${path} was unreadable and could not be moved aside.\n`)
  }
  return true
}

export function loadConfig(): ByteConfig {
  const path = configPath()
  let raw: string
  try {
    raw = readFileSync(path, 'utf8')
  } catch {
    // No file yet (first run) is normal: start from defaults without warning or backup.
    return blankConfig()
  }
  try {
    const data = JSON.parse(raw) as ByteConfig
    // The top level must be a plain object, and `profiles` must be a plain object whose every
    // value is itself a plain (non-array) profile object. A truthy-but-wrong profiles value
    // (a string/number/array) is corrupt: quarantine it and start fresh rather than letting
    // the rest of the CLI index a scalar by character position (BV-049).
    if (!isPlainObject(data) || !isValidProfiles((data as ByteConfig).profiles)) {
      backupCorruptFile(path, 'config')
      return blankConfig()
    }
    return data
  } catch {
    // The file exists but is not valid JSON: quarantine it (never clobber) then fall back.
    backupCorruptFile(path, 'config')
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

// Outcome of resetConfig, so the `config reset` command can report what it did.
export interface ResetResult {
  // 'all' wiped the whole config back to a single blank default profile; 'profile' reset just
  // the named profile to defaults, keeping the others.
  scope: 'all' | 'profile'
  profile?: string
  // Absolute path of the backup copy taken before the reset, when an existing config was found.
  backup?: string
}

// Recover from a wedged config by reinitializing it, ALWAYS taking a timestamped backup first
// so nothing is lost (the user can diff/restore). With no `profile` the whole config is reset
// to a single blank default profile. With a `profile` only that profile is reset to defaults;
// if it was the active profile and is the last one, the active profile falls back to default.
// The backup is a side copy (`<path>.bak-<ISO-ts>`); the live file is then rewritten atomically.
export function resetConfig(profile?: string): ResetResult {
  const path = configPath()
  let backup: string | undefined
  if (existsSync(path)) {
    backup = `${path}.bak-${new Date().toISOString().replace(/[:.]/g, '-')}`
    try {
      writeFileSync(backup, readFileSync(path), { mode: 0o600 })
    } catch {
      // If we cannot read/copy the old file (e.g. it is corrupt or locked) proceed with the
      // reset anyway (the goal is to get back to a working config) but report no backup.
      backup = undefined
    }
  }

  if (!profile) {
    saveConfig(blankConfig())
    return { scope: 'all', backup }
  }

  // Per-profile reset: read whatever we can, replace just this profile with a blank one, and
  // keep the active-profile pointer valid.
  const cfg = loadConfig()
  cfg.profiles[profile] = blankProfile()
  if (cfg.current_profile === profile && !cfg.profiles[cfg.current_profile]) {
    cfg.current_profile = 'default'
  }
  if (!cfg.profiles.default) cfg.profiles.default = blankProfile()
  saveConfig(cfg)
  return { scope: 'profile', profile, backup }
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

// Last 4 chars of the active key's PREFIX identity (the server-stored 24-char key_prefix).
// `keys list`, `status`, and `profiles list` all display the key_prefix tail, so the profile
// view must reduce a full secret to the same 24-char prefix before slicing; slicing the raw
// secret printed a suffix that matched no listing row. Returns undefined when no key is set.
export function keySuffix(keyOrPrefix?: string): string | undefined {
  if (!keyOrPrefix) return undefined
  return keyOrPrefix.slice(0, 24).slice(-4)
}

// Assemble the static half of the profile view. `keyOrPrefix` is the active key (or its
// stored prefix); `dynamic` carries the preset/mode the caller resolved from the API.
// `overrides` lets the caller substitute the base/dashboard the HTTP client ACTUALLY resolved
// (e.g. from --base-url / BYTE_BASE_URL via baseUrlFrom), so `config`/`env` display the same
// endpoint the request goes to instead of the stored profile value (P1-02). When an override
// is absent the stored profile (or the built-in default) is used, so behavior is unchanged for
// a profile with no env/flag override.
export function profileView(
  profile: string,
  keyOrPrefix?: string,
  dynamic: { preset?: string; mode?: string } = {},
  overrides: { base_url?: string; dashboard_url?: string } = {},
): ProfileView {
  const p = getProfile(profile)
  return {
    profile,
    base_url: overrides.base_url || p.base_url || DEFAULT_BASE_URL,
    dashboard_url: overrides.dashboard_url || p.dashboard_url || DEFAULT_DASHBOARD_URL,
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
