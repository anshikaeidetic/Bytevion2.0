import { readFileSync, renameSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

import { byteDir } from './paths'

// Per-profile record of what `byte connect` wired and with which model/preset, so
// `byte sync` can re-apply the current key/model to every wired tool without re-querying.
export interface Wiring {
  model?: string
  preset?: string
  tools: string[]
}

type WiringStore = Record<string, Wiring>

function wiringPath(): string {
  return join(byteDir(), 'wiring.json')
}

function load(): WiringStore {
  try {
    const data = JSON.parse(readFileSync(wiringPath(), 'utf8')) as WiringStore
    return data && typeof data === 'object' ? data : {}
  } catch {
    return {}
  }
}

function persist(store: WiringStore): void {
  const path = wiringPath()
  const tmp = `${path}.tmp`
  writeFileSync(tmp, `${JSON.stringify(store, null, 2)}\n`, { mode: 0o600 })
  renameSync(tmp, path)
}

export function getWiring(profile: string): Wiring {
  return load()[profile] || { tools: [] }
}

export function setWiring(profile: string, patch: Partial<Wiring>): void {
  const store = load()
  const current = store[profile] || { tools: [] }
  store[profile] = { ...current, ...patch }
  persist(store)
}

export function addWiredTool(profile: string, key: string): void {
  const store = load()
  const current = store[profile] || { tools: [] }
  if (!current.tools.includes(key)) current.tools = [...current.tools, key]
  store[profile] = current
  persist(store)
}

export function setSelectedModel(profile: string, model: string): void {
  if (model) setWiring(profile, { model })
}

export function setSelectedPreset(profile: string, preset: string): void {
  if (preset) setWiring(profile, { preset })
}
