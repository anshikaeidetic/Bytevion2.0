import { existsSync } from 'node:fs'
import { homedir } from 'node:os'
import { delimiter, join } from 'node:path'

import { findIntegration, listIntegrations } from './integrations'

export interface DetectedTool {
  key: string
  title: string
  installed: boolean
  reason: 'binary' | 'config' | 'both' | 'none'
  canAutoWrite: boolean
  configPath?: string
}

// Per-tool detection hints: binaries we look for on PATH, and config dirs/files whose
// presence also implies the tool is installed. Keys must match integrations.ts entries.
const PROBES: Record<string, { bins: string[]; configs: string[] }> = {
  opencode: { bins: ['opencode'], configs: [join(homedir(), '.config', 'opencode')] },
  'claude-code': { bins: ['claude'], configs: [join(homedir(), '.claude')] },
  codex: { bins: ['codex'], configs: [process.env.CODEX_HOME || join(homedir(), '.codex')] },
  cursor: { bins: ['cursor'], configs: [] },
  cline: { bins: [], configs: [] },
  aider: { bins: ['aider'], configs: [join(homedir(), '.aider.conf.yml')] },
  continue: { bins: ['cn'], configs: [join(homedir(), '.continue')] },
  zed: { bins: ['zed', 'zeditor'], configs: [join(homedir(), '.config', 'zed')] },
  goose: { bins: ['goose'], configs: [] },
  'gemini-cli': { bins: ['gemini'], configs: [] },
  'qwen-code': { bins: ['qwen'], configs: [] },
}

function exists(path: string): boolean {
  try {
    return existsSync(path)
  } catch {
    return false
  }
}

function binaryOnPath(name: string): boolean {
  const dirs = (process.env.PATH || '').split(delimiter).filter(Boolean)
  const exts = process.platform === 'win32' ? (process.env.PATHEXT || '.EXE;.CMD;.BAT;.PS1').split(';').filter(Boolean) : ['']
  for (const dir of dirs) {
    if (process.platform !== 'win32' && exists(join(dir, name))) return true
    for (const ext of exts) {
      if (exists(join(dir, name + ext))) return true
    }
  }
  return false
}

function hasWriter(key: string): boolean {
  const integ = findIntegration(key)
  if (!integ) return false
  try {
    return Boolean(integ.build({ baseUrl: '', byteKey: '', modelAlias: '' }).settingsFile)
  } catch {
    return false
  }
}

// Inspect the local machine for installed coding agents (PATH binaries + known config
// dirs). Pure filesystem + env reads — no process spawning, sandbox-safe and fast.
export function detectTools(): DetectedTool[] {
  const known = new Set(listIntegrations().map((i) => i.key))
  const out: DetectedTool[] = []
  for (const [key, probe] of Object.entries(PROBES)) {
    if (!known.has(key)) continue
    const integ = findIntegration(key)
    if (!integ) continue
    const hasBin = probe.bins.some(binaryOnPath)
    const cfgPath = probe.configs.find(exists)
    const hasCfg = Boolean(cfgPath)
    if (!hasBin && !hasCfg) {
      out.push({ key, title: integ.title, installed: false, reason: 'none', canAutoWrite: hasWriter(key) })
      continue
    }
    out.push({
      key,
      title: integ.title,
      installed: true,
      reason: hasBin && hasCfg ? 'both' : hasBin ? 'binary' : 'config',
      canAutoWrite: hasWriter(key),
      configPath: cfgPath,
    })
  }
  return out
}
