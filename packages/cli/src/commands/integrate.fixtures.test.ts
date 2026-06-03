// Fixtures for the integrate/connect/sync hardening tests: registry-shaped stubs (the
// verifyPath + endpointFrom hooks the real registry will expose) and parsed config objects
// for the tools Byte auto-writes. Shared across the test files. Named *.test.ts so oclif's
// command discovery (which scans dist/commands) skips it instead of treating it as a command;
// it defines no test() cases, only shared fixture exports.
import type { SettingsFile } from '../lib/integrations'
import type { RegistryEntry } from './integrate'

export const GATEWAY = 'https://gw.example.test'

// A wired Claude Code settings.json (anthropic): the writer set env.ANTHROPIC_BASE_URL to the
// gateway base-url (no /v1), so verifyPath points there and endpointFrom reads it back.
export const claudeWiredConfig = {
  env: { ANTHROPIC_BASE_URL: GATEWAY, ANTHROPIC_AUTH_TOKEN: 'byte_sk_live_abc' },
}

export const claudeUnwiredConfig = {
  env: { ANTHROPIC_BASE_URL: 'https://api.anthropic.com', ANTHROPIC_AUTH_TOKEN: 'sk-ant-real' },
}

// A wired Codex config.toml (openai): base_url carries the /v1 suffix.
export const codexWiredConfig = {
  model_provider: 'byte',
  model: 'auto',
  model_providers: { byte: { name: 'Byte', base_url: `${GATEWAY}/v1`, wire_api: 'chat', env_key: 'BYTE_API_KEY' } },
}

// Registry stub for an anthropic tool, mirroring the real hooks. endpointFrom reads the
// configured base-url; verifyPath is the dotted key the writer set.
export function anthropicEntry(over: Partial<RegistryEntry> = {}): RegistryEntry {
  return {
    key: 'claude-code',
    aliases: [],
    title: 'Claude Code',
    compat: 'anthropic',
    build: () => ({ env: [], instructions: [] }),
    verifyPath: ['env', 'ANTHROPIC_BASE_URL'],
    endpointFrom: (cfg: any) => cfg?.env?.ANTHROPIC_BASE_URL,
    ...over,
  }
}

// Registry stub for an openai tool (Codex-style nested base_url).
export function openaiEntry(over: Partial<RegistryEntry> = {}): RegistryEntry {
  return {
    key: 'codex',
    aliases: [],
    title: 'Codex CLI',
    compat: 'openai',
    build: () => ({ env: [], instructions: [] }),
    verifyPath: ['model_providers', 'byte', 'base_url'],
    endpointFrom: (cfg: any) => cfg?.model_providers?.byte?.base_url,
    ...over,
  }
}

// An entry with NO hardening hooks: exercises the never-worse fallback to today's behavior.
export function legacyEntry(over: Partial<RegistryEntry> = {}): RegistryEntry {
  return {
    key: 'aider',
    aliases: [],
    title: 'Aider',
    compat: 'openai',
    build: () => ({ env: [], instructions: [] }),
    ...over,
  }
}

// Build a SettingsFile whose apply() writes the gateway provider into a JSON config, for the
// write/dry-run/atomic tests. Mirrors the opencode-style writer.
export function jsonSettingsFile(path: string, baseUrl = GATEWAY): SettingsFile {
  return {
    path,
    format: 'json',
    apply: (existing: any) => {
      const cfg = existing && typeof existing === 'object' ? existing : {}
      const provider = { ...(cfg.provider ?? {}) }
      provider.byte = { ...(provider.byte ?? {}), name: 'Byte', options: { baseURL: `${baseUrl}/v1`, apiKey: '{env:BYTE_API_KEY}' } }
      return { ...cfg, provider, model: 'byte/auto' }
    },
  }
}

// A SettingsFile that always throws from apply(), to assert callers refuse to write/clobber.
export function brokenSettingsFile(path: string): SettingsFile {
  return {
    path,
    format: 'json',
    apply: () => {
      throw new Error('cannot render')
    },
  }
}
