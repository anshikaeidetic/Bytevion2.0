import { readFileSync, renameSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

import { byteDir } from './paths'

// One wired tool, recorded as a manifest entry so `bytevion sync` can reconcile + re-verify
// instead of blindly re-running every integration. `checksum` is over the bytes Byte last
// wrote, so drift (a hand-edit or a key/model change) is detectable without re-parsing.
export interface ToolEntry {
  key: string
  // The model alias last wired for this tool (empty string when unknown / legacy).
  model: string
  // Absolute path of the config file Byte wrote (empty for tools wired via env only).
  path: string
  // The gateway base-url that was written into the config (empty when unknown / legacy).
  baseUrl: string
  // Checksum of the serialized config Byte last wrote, for drift detection.
  checksum: string
  // ISO timestamp of the last successful post-write verification (empty if never verified).
  lastVerifiedAt: string
}

// Per-profile record of what `bytevion connect` wired and with which model/preset, so
// `bytevion sync` can re-apply the current key/model to every wired tool without re-querying.
export interface Wiring {
  model?: string
  preset?: string
  tools: ToolEntry[]
}

type WiringStore = Record<string, Wiring>

function wiringPath(): string {
  return join(byteDir(), 'wiring.json')
}

// Upgrade a stored entry to the current ToolEntry shape. Back-compat: older manifests
// recorded `tools` as a bare string[] (just the key), so a string becomes a sparse entry.
function normalizeEntry(raw: unknown): ToolEntry | undefined {
  if (typeof raw === 'string') {
    if (!raw) return undefined
    return { key: raw, model: '', path: '', baseUrl: '', checksum: '', lastVerifiedAt: '' }
  }
  if (raw && typeof raw === 'object') {
    const e = raw as Partial<ToolEntry>
    if (typeof e.key !== 'string' || !e.key) return undefined
    return {
      key: e.key,
      model: typeof e.model === 'string' ? e.model : '',
      path: typeof e.path === 'string' ? e.path : '',
      baseUrl: typeof e.baseUrl === 'string' ? e.baseUrl : '',
      checksum: typeof e.checksum === 'string' ? e.checksum : '',
      lastVerifiedAt: typeof e.lastVerifiedAt === 'string' ? e.lastVerifiedAt : '',
    }
  }
  return undefined
}

function normalizeWiring(raw: unknown): Wiring {
  const w = (raw && typeof raw === 'object' ? raw : {}) as Partial<Wiring> & { tools?: unknown }
  const tools = Array.isArray(w.tools) ? w.tools.map(normalizeEntry).filter((e): e is ToolEntry => Boolean(e)) : []
  const out: Wiring = { tools }
  if (typeof w.model === 'string') out.model = w.model
  if (typeof w.preset === 'string') out.preset = w.preset
  return out
}

function load(): WiringStore {
  let data: unknown
  try {
    data = JSON.parse(readFileSync(wiringPath(), 'utf8'))
  } catch {
    return {}
  }
  if (!data || typeof data !== 'object') return {}
  const store: WiringStore = {}
  for (const [profile, raw] of Object.entries(data as Record<string, unknown>)) {
    store[profile] = normalizeWiring(raw)
  }
  return store
}

function persist(store: WiringStore): void {
  const path = wiringPath()
  const tmp = `${path}.tmp`
  writeFileSync(tmp, `${JSON.stringify(store, null, 2)}\n`, { mode: 0o600 })
  renameSync(tmp, path)
}

function emptyEntry(key: string): ToolEntry {
  return { key, model: '', path: '', baseUrl: '', checksum: '', lastVerifiedAt: '' }
}

export function getWiring(profile: string): Wiring {
  return load()[profile] || { tools: [] }
}

// The keys of every wired tool, in order. Back-compat shim for callers that only need the
// list of tool keys (the legacy `wiring.tools` string[] semantics).
export function toolKeys(wiring: Wiring): string[] {
  return wiring.tools.map((t) => t.key)
}

export function setWiring(profile: string, patch: Partial<Wiring>): void {
  const store = load()
  const current = store[profile] || { tools: [] }
  store[profile] = { ...current, ...patch }
  persist(store)
}

// Record (or update) a wired tool. Merges `detail` over any existing entry so re-wiring a
// tool refreshes its path/model/baseUrl/checksum without dropping a prior lastVerifiedAt.
export function addWiredTool(profile: string, key: string, detail: Partial<Omit<ToolEntry, 'key'>> = {}): void {
  const store = load()
  const current = store[profile] || { tools: [] }
  const idx = current.tools.findIndex((t) => t.key === key)
  if (idx === -1) {
    current.tools = [...current.tools, { ...emptyEntry(key), ...detail }]
  } else {
    const next = [...current.tools]
    next[idx] = { ...next[idx], ...detail }
    current.tools = next
  }
  store[profile] = current
  persist(store)
}

// Stamp a tool as verified now and pin the checksum/baseUrl/model it was verified against,
// so `bytevion sync` can detect drift against the last known-good state.
export function recordVerified(
  profile: string,
  key: string,
  detail: Partial<Omit<ToolEntry, 'key' | 'lastVerifiedAt'>> = {},
): void {
  addWiredTool(profile, key, { ...detail, lastVerifiedAt: new Date().toISOString() })
}

// Drop a wired tool from the manifest (used by `bytevion disconnect`). Returns the removed
// entry so the caller can act on its recorded path/baseUrl, or undefined when the tool was
// not wired for this profile. Persists only when something actually changed.
export function removeWiredTool(profile: string, key: string): ToolEntry | undefined {
  const store = load()
  const current = store[profile]
  if (!current) return undefined
  const idx = current.tools.findIndex((t) => t.key === key)
  if (idx === -1) return undefined
  const [removed] = current.tools.splice(idx, 1)
  store[profile] = current
  persist(store)
  return removed
}

export function setSelectedModel(profile: string, model: string): void {
  if (model) setWiring(profile, { model })
}

export function setSelectedPreset(profile: string, preset: string): void {
  if (preset) setWiring(profile, { preset })
}
