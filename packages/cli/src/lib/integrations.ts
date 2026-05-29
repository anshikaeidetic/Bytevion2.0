import { homedir } from 'node:os'
import { join } from 'node:path'

export type Compat = 'openai' | 'anthropic'

export interface IntegrationContext {
  baseUrl: string
  byteKey: string
}

export interface SettingsFile {
  path: string
  apply: (existing: any) => any
}

export interface IntegrationResult {
  env: Array<[string, string]>
  instructions: string[]
  settingsFile?: SettingsFile
}

export interface Integration {
  key: string
  aliases: string[]
  title: string
  compat: Compat
  build: (ctx: IntegrationContext) => IntegrationResult
}

const INTEGRATIONS: Integration[] = [
  {
    key: 'claude-code',
    aliases: ['claudecode', 'claude'],
    title: 'Claude Code',
    compat: 'anthropic',
    build: ({ baseUrl, byteKey }) => ({
      env: [
        ['ANTHROPIC_BASE_URL', baseUrl],
        ['ANTHROPIC_AUTH_TOKEN', byteKey],
      ],
      instructions: [
        'Claude Code reads ANTHROPIC_BASE_URL + ANTHROPIC_AUTH_TOKEN from its environment',
        'or from ~/.claude/settings.json. Set the env vars below, or use --write to update',
        'the settings file. Then start Claude Code as usual.',
      ],
      settingsFile: {
        path: join(homedir(), '.claude', 'settings.json'),
        apply: (existing: any) => ({
          ...(existing && typeof existing === 'object' ? existing : {}),
          env: {
            ...(existing?.env && typeof existing.env === 'object' ? existing.env : {}),
            ANTHROPIC_BASE_URL: baseUrl,
            ANTHROPIC_AUTH_TOKEN: byteKey,
          },
        }),
      },
    }),
  },
  {
    key: 'codex',
    aliases: ['codex-cli', 'openai-codex'],
    title: 'Codex CLI',
    compat: 'openai',
    build: ({ baseUrl, byteKey }) => ({
      env: [
        ['OPENAI_BASE_URL', `${baseUrl}/v1`],
        ['OPENAI_API_KEY', byteKey],
      ],
      instructions: [
        'Codex CLI uses OPENAI_BASE_URL + OPENAI_API_KEY. Set the env vars below',
        '(or add a matching model_provider base_url in ~/.codex/config.toml), then run codex.',
      ],
    }),
  },
  {
    key: 'cursor',
    aliases: [],
    title: 'Cursor',
    compat: 'openai',
    build: ({ baseUrl, byteKey }) => ({
      env: [],
      instructions: [
        'In Cursor: Settings -> Models -> enable "Override OpenAI Base URL", then set',
        `  Base URL: ${baseUrl}/v1`,
        `  API Key:  ${byteKey}`,
        'Pick a model from the list (populated from Byte once a provider is connected).',
      ],
    }),
  },
  {
    key: 'cline',
    aliases: [],
    title: 'Cline (VS Code)',
    compat: 'openai',
    build: ({ baseUrl, byteKey }) => ({
      env: [],
      instructions: [
        'In Cline: set API Provider = "OpenAI Compatible", then',
        `  Base URL: ${baseUrl}/v1`,
        `  API Key:  ${byteKey}`,
        '  Model:    an enabled alias (see `byte providers test <id>`).',
      ],
    }),
  },
  {
    key: 'aider',
    aliases: [],
    title: 'Aider',
    compat: 'openai',
    build: ({ baseUrl, byteKey }) => ({
      env: [
        ['OPENAI_API_BASE', `${baseUrl}/v1`],
        ['OPENAI_API_KEY', byteKey],
      ],
      instructions: [
        'Aider honors OPENAI_API_BASE + OPENAI_API_KEY (or ~/.aider.conf.yml: openai-api-base).',
        'Set the env vars below, then run e.g. `aider --model openai/<alias>`.',
      ],
    }),
  },
  {
    key: 'openai',
    aliases: ['openai-sdk'],
    title: 'OpenAI SDK',
    compat: 'openai',
    build: ({ baseUrl, byteKey }) => ({
      env: [
        ['OPENAI_BASE_URL', `${baseUrl}/v1`],
        ['OPENAI_API_KEY', byteKey],
      ],
      instructions: [
        'Python:',
        `  from openai import OpenAI`,
        `  client = OpenAI(base_url="${baseUrl}/v1", api_key="${byteKey}")`,
        'JavaScript:',
        `  import OpenAI from "openai"`,
        `  const client = new OpenAI({ baseURL: "${baseUrl}/v1", apiKey: "${byteKey}" })`,
      ],
    }),
  },
  {
    key: 'anthropic',
    aliases: ['anthropic-sdk'],
    title: 'Anthropic SDK',
    compat: 'anthropic',
    build: ({ baseUrl, byteKey }) => ({
      env: [
        ['ANTHROPIC_BASE_URL', baseUrl],
        ['ANTHROPIC_AUTH_TOKEN', byteKey],
      ],
      instructions: [
        'Python:',
        `  from anthropic import Anthropic`,
        `  client = Anthropic(base_url="${baseUrl}", auth_token="${byteKey}")`,
        'JavaScript:',
        `  import Anthropic from "@anthropic-ai/sdk"`,
        `  const client = new Anthropic({ baseURL: "${baseUrl}", authToken: "${byteKey}" })`,
      ],
    }),
  },
]

export function listIntegrations(): Integration[] {
  return INTEGRATIONS
}

export function findIntegration(name: string): Integration | undefined {
  const needle = name.toLowerCase()
  return INTEGRATIONS.find((i) => i.key === needle || i.aliases.includes(needle))
}
