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

interface Probe {
  bins: string[]
  configs: string[]
}

const xdg = (): string => process.env.XDG_CONFIG_HOME || join(homedir(), '.config')
const xdgJoin = (...parts: string[]): string => join(xdg(), ...parts)
const home = (...parts: string[]): string => join(homedir(), ...parts)

// Per-tool detection hints: binaries we look for on PATH, and config dirs/files whose
// presence also implies the tool is installed. Keys MUST match integrations.ts entries;
// detectTools() iterates listIntegrations() so the two registries can never drift.
const PROBES: Record<string, Probe> = {
  // --- CLIs / coding agents that ship a binary ---
  opencode: { bins: ['opencode'], configs: [xdgJoin('opencode')] },
  'claude-code': { bins: ['claude'], configs: [home('.claude')] },
  codex: { bins: ['codex'], configs: [process.env.CODEX_HOME || home('.codex')] },
  cursor: { bins: ['cursor'], configs: [] },
  cline: { bins: [], configs: [] },
  aider: { bins: ['aider'], configs: [home('.aider.conf.yml')] },
  continue: { bins: ['cn'], configs: [home('.continue')] },
  zed: { bins: ['zed', 'zeditor'], configs: [xdgJoin('zed')] },
  goose: { bins: ['goose'], configs: [xdgJoin('goose')] },
  'gemini-cli': { bins: ['gemini'], configs: [home('.gemini')] },
  'qwen-code': { bins: ['qwen'], configs: [] },
  kilo: { bins: ['kilo', 'kilocode'], configs: [] },
  'open-interpreter': { bins: ['interpreter'], configs: [] },
  tabby: { bins: ['tabby'], configs: [home('.tabby')] },
  cody: { bins: ['cody'], configs: [] },
  copilot: { bins: ['copilot'], configs: [] },
  'copilot-cli': { bins: ['copilot'], configs: [] },
  'kimi-cli': { bins: ['kimi'], configs: [] },
  roo: { bins: ['roo'], configs: [] },
  windsurf: { bins: ['windsurf'], configs: [] },
  crush: { bins: ['crush'], configs: [xdgJoin('crush')] },
  droid: { bins: ['droid'], configs: [home('.factory')] },

  // --- newly-added CLIs / agents ---
  plandex: { bins: ['plandex', 'pdx'], configs: [home('.plandex-home-v2'), home('.plandex')] },
  gptme: { bins: ['gptme'], configs: [xdgJoin('gptme')] },
  'shell-gpt': { bins: ['sgpt'], configs: [xdgJoin('shell_gpt')] },
  llm: { bins: ['llm'], configs: [xdgJoin('io.datasette.llm')] },
  mods: { bins: ['mods'], configs: [xdgJoin('mods')] },
  fabric: { bins: ['fabric'], configs: [xdgJoin('fabric'), home('.config', 'fabric')] },
  chatblade: { bins: ['chatblade'], configs: [] },
  'cody-cli': { bins: ['cody'], configs: [] },
  mentat: { bins: ['mentat'], configs: [home('.mentat')] },
  sweep: { bins: ['sweep'], configs: [] },
  'amazon-q': { bins: ['q'], configs: [home('.aws', 'amazonq')] },
  void: { bins: ['void'], configs: [] },
  pearai: { bins: ['pearai'], configs: [home('.pearai')] },
  melty: { bins: ['melty'], configs: [] },
  'gpt-engineer': { bins: ['gpt-engineer', 'gpte'], configs: [] },
  'smol-developer': { bins: ['smol-dev', 'smol'], configs: [] },
  librechat: { bins: ['librechat'], configs: [] },
  'litellm-proxy': { bins: ['litellm'], configs: [] },
  aichat: { bins: ['aichat'], configs: [xdgJoin('aichat')] },
  tgpt: { bins: ['tgpt'], configs: [] },
  'chatgpt-cli': { bins: ['chatgpt'], configs: [home('.chatgpt-cli')] },

  // --- IDE / editor plugins (config-dir presence only) ---
  tabnine: { bins: [], configs: [home('.config', 'TabNine'), home('Library', 'Preferences', 'TabNine')] },
  refact: { bins: ['refact'], configs: [home('.cache', 'refact')] },
  pieces: { bins: ['pieces'], configs: [home('.pieces')] },
  'jetbrains-ai': { bins: [], configs: [] },
  'bolt-diy': { bins: [], configs: [] },

  // --- Neovim plugins (lazy/packer install dirs) ---
  'avante-nvim': { bins: [], configs: [home('.local', 'share', 'nvim', 'lazy', 'avante.nvim'), xdgJoin('nvim')] },
  'codecompanion-nvim': { bins: [], configs: [home('.local', 'share', 'nvim', 'lazy', 'codecompanion.nvim')] },
  'gen-nvim': { bins: [], configs: [home('.local', 'share', 'nvim', 'lazy', 'gen.nvim')] },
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

// The config path Byte would write for a tool (if it has an auto-writer), or the first
// known config dir/file we probe for it. Lets callers point a user straight at the file.
export function configPathFor(key: string): string | undefined {
  const integ = findIntegration(key)
  if (integ) {
    try {
      const file = integ.build({ baseUrl: '', byteKey: '', modelAlias: 'auto' }).settingsFile
      if (file?.path) return file.path
    } catch {
      /* fall through to probe dirs */
    }
  }
  return PROBES[key]?.configs[0]
}

// Inspect the local machine for installed coding agents (PATH binaries + known config
// dirs). Pure filesystem + env reads, no process spawning, sandbox-safe and fast.
// Iterates the integration registry so every wired tool is reported (single source).
export function detectTools(): DetectedTool[] {
  const out: DetectedTool[] = []
  for (const integ of listIntegrations()) {
    const key = integ.key
    const probe = PROBES[key] ?? { bins: [], configs: [] }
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
