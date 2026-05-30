import { homedir } from 'node:os'
import { join } from 'node:path'

import { codexConfigPath, zedSettingsPath } from './paths'

export type Compat = 'openai' | 'anthropic'

export interface IntegrationContext {
  baseUrl: string
  byteKey: string
  modelAlias: string
}

export interface SettingsFile {
  path: string
  // Native format of the target config. Defaults to JSON; Codex uses TOML.
  format?: 'json' | 'toml'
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

const openaiEnv = (ctx: IntegrationContext): Array<[string, string]> => [
  ['OPENAI_BASE_URL', `${ctx.baseUrl}/v1`],
  ['OPENAI_API_KEY', ctx.byteKey],
]
const anthropicEnv = (ctx: IntegrationContext): Array<[string, string]> => [
  ['ANTHROPIC_BASE_URL', ctx.baseUrl],
  ['ANTHROPIC_AUTH_TOKEN', ctx.byteKey],
]

const INTEGRATIONS: Integration[] = [
  {
    key: 'claude-code',
    aliases: ['claudecode', 'claude'],
    title: 'Claude Code',
    compat: 'anthropic',
    build: (ctx) => ({
      env: anthropicEnv(ctx),
      instructions: [
        'Claude Code reads ANTHROPIC_BASE_URL + ANTHROPIC_AUTH_TOKEN (env or ~/.claude/settings.json).',
        'Set the env vars below (or use --write), then start Claude Code.',
      ],
      settingsFile: {
        path: join(homedir(), '.claude', 'settings.json'),
        apply: (existing) => ({
          ...(existing && typeof existing === 'object' ? existing : {}),
          env: { ...(existing?.env ?? {}), ANTHROPIC_BASE_URL: ctx.baseUrl, ANTHROPIC_AUTH_TOKEN: ctx.byteKey },
        }),
      },
    }),
  },
  {
    key: 'codex',
    aliases: ['codex-cli', 'openai-codex'],
    title: 'Codex CLI',
    compat: 'openai',
    build: (ctx) => ({
      env: [['BYTE_API_KEY', ctx.byteKey]],
      instructions: [
        `Wires the "byte" provider in ${codexConfigPath()} (model: ${ctx.modelAlias}).`,
        'Export BYTE_API_KEY (above) so Codex reads it via env_key.',
      ],
      settingsFile: {
        path: codexConfigPath(),
        format: 'toml',
        apply: (existing) => {
          const cfg = existing && typeof existing === 'object' ? existing : {}
          const providers = { ...(cfg.model_providers ?? {}) }
          providers.byte = { ...(providers.byte ?? {}), name: 'Byte', base_url: `${ctx.baseUrl}/v1`, wire_api: 'chat', env_key: 'BYTE_API_KEY' }
          return { ...cfg, model_provider: 'byte', model: ctx.modelAlias, model_providers: providers }
        },
      },
    }),
  },
  {
    key: 'opencode',
    aliases: ['oc'],
    title: 'opencode',
    compat: 'openai',
    build: (ctx) => ({
      env: [['BYTE_API_KEY', ctx.byteKey]],
      instructions: [
        `Wires the "byte" provider in ~/.config/opencode/opencode.json (model: byte/${ctx.modelAlias}).`,
        'Export BYTE_API_KEY (above) so opencode can read {env:BYTE_API_KEY}.',
      ],
      settingsFile: {
        path: join(homedir(), '.config', 'opencode', 'opencode.json'),
        apply: (existing) => {
          const cfg = existing && typeof existing === 'object' ? existing : {}
          const provider = { ...(cfg.provider ?? {}) }
          const byte = provider.byte ?? {}
          provider.byte = {
            npm: '@ai-sdk/openai-compatible',
            name: 'Byte',
            ...byte,
            options: { ...(byte.options ?? {}), baseURL: `${ctx.baseUrl}/v1`, apiKey: '{env:BYTE_API_KEY}' },
            models: { ...(byte.models ?? {}), [ctx.modelAlias]: { name: ctx.modelAlias } },
          }
          return { $schema: cfg.$schema ?? 'https://opencode.ai/config.json', ...cfg, provider, model: `byte/${ctx.modelAlias}` }
        },
      },
    }),
  },
  {
    key: 'cursor',
    aliases: [],
    title: 'Cursor',
    compat: 'openai',
    build: (ctx) => ({
      env: [],
      instructions: ['Cursor → Settings → Models → "Override OpenAI Base URL":', `  Base URL: ${ctx.baseUrl}/v1`, `  API Key:  ${ctx.byteKey}`, `  Model:    ${ctx.modelAlias}`],
    }),
  },
  {
    key: 'cline',
    aliases: [],
    title: 'Cline (VS Code)',
    compat: 'openai',
    build: (ctx) => ({
      env: [],
      instructions: ['Cline → API Provider "OpenAI Compatible":', `  Base URL: ${ctx.baseUrl}/v1`, `  API Key:  ${ctx.byteKey}`, `  Model:    ${ctx.modelAlias}`],
    }),
  },
  {
    key: 'aider',
    aliases: [],
    title: 'Aider',
    compat: 'openai',
    build: (ctx) => ({
      env: [['OPENAI_API_BASE', `${ctx.baseUrl}/v1`], ['OPENAI_API_KEY', ctx.byteKey]],
      instructions: ['Aider honors OPENAI_API_BASE + OPENAI_API_KEY (or ~/.aider.conf.yml openai-api-base).', `Run e.g. aider --model openai/${ctx.modelAlias}`],
    }),
  },
  {
    key: 'continue',
    aliases: ['continue-dev'],
    title: 'Continue.dev',
    compat: 'openai',
    build: (ctx) => ({
      env: [],
      instructions: ['Continue → ~/.continue/config.yaml add a model:', `  - provider: openai`, `    apiBase: ${ctx.baseUrl}/v1`, `    apiKey: ${ctx.byteKey}`, `    model: ${ctx.modelAlias}`],
    }),
  },
  {
    key: 'roo',
    aliases: ['roo-code'],
    title: 'Roo Code',
    compat: 'openai',
    build: (ctx) => ({
      env: [],
      instructions: ['Roo Code → OpenAI Compatible provider:', `  Base URL: ${ctx.baseUrl}/v1`, `  API Key:  ${ctx.byteKey}`, `  Model:    ${ctx.modelAlias}`],
    }),
  },
  {
    key: 'windsurf',
    aliases: [],
    title: 'Windsurf',
    compat: 'openai',
    build: (ctx) => ({
      env: openaiEnv(ctx),
      instructions: ['Windsurf → custom/OpenAI-compatible model settings:', `  Base URL: ${ctx.baseUrl}/v1`, `  API Key:  ${ctx.byteKey}`],
    }),
  },
  {
    key: 'zed',
    aliases: [],
    title: 'Zed',
    compat: 'openai',
    build: (ctx) => ({
      env: [['BYTE_API_KEY', ctx.byteKey]],
      instructions: [
        `Wires an OpenAI-compatible "byte" provider in ${zedSettingsPath()} (model ${ctx.modelAlias}).`,
        'Enter the BYTE_API_KEY (above) when Zed prompts for the provider key.',
      ],
      settingsFile: {
        path: zedSettingsPath(),
        format: 'json',
        apply: (existing) => {
          const cfg = existing && typeof existing === 'object' ? existing : {}
          const languageModels = { ...(cfg.language_models ?? {}) }
          const openaiCompatible = { ...(languageModels.openai_compatible ?? {}) }
          openaiCompatible.byte = { ...(openaiCompatible.byte ?? {}), api_url: `${ctx.baseUrl}/v1`, available_models: [{ name: ctx.modelAlias }] }
          languageModels.openai_compatible = openaiCompatible
          return { ...cfg, language_models: languageModels }
        },
      },
    }),
  },
  {
    key: 'goose',
    aliases: [],
    title: 'Goose (Block)',
    compat: 'openai',
    build: (ctx) => ({
      env: openaiEnv(ctx),
      instructions: ['Goose → configure an OpenAI-compatible provider (BYOM) using the env vars below.'],
    }),
  },
  {
    key: 'kilo',
    aliases: ['kilo-code'],
    title: 'Kilo Code',
    compat: 'openai',
    build: (ctx) => ({
      env: [],
      instructions: ['Kilo Code → OpenAI Compatible provider:', `  Base URL: ${ctx.baseUrl}/v1`, `  API Key:  ${ctx.byteKey}`, `  Model:    ${ctx.modelAlias}`],
    }),
  },
  {
    key: 'open-interpreter',
    aliases: ['oi', 'interpreter'],
    title: 'Open Interpreter',
    compat: 'openai',
    build: (ctx) => ({
      env: openaiEnv(ctx),
      instructions: [`Run: interpreter --api_base ${ctx.baseUrl}/v1 --api_key ${ctx.byteKey} --model ${ctx.modelAlias}`],
    }),
  },
  {
    key: 'tabby',
    aliases: [],
    title: 'Tabby',
    compat: 'openai',
    build: (ctx) => ({
      env: [],
      instructions: ['Tabby → HTTP model connector (OpenAI-compatible):', `  kind: openai/chat, model: ${ctx.modelAlias}`, `  api_endpoint: ${ctx.baseUrl}/v1, api_key: ${ctx.byteKey}`],
    }),
  },
  {
    key: 'cody',
    aliases: [],
    title: 'Cody (Sourcegraph)',
    compat: 'openai',
    build: (ctx) => ({
      env: [],
      instructions: ['Cody (enterprise) → model config, openaicompatible endpoint:', `  url: ${ctx.baseUrl}/v1, accessToken: ${ctx.byteKey}`],
    }),
  },
  {
    key: 'copilot',
    aliases: ['github-copilot'],
    title: 'GitHub Copilot (BYOK)',
    compat: 'openai',
    build: (ctx) => ({
      env: [['COPILOT_PROVIDER_BASE_URL', `${ctx.baseUrl}/v1`], ['COPILOT_PROVIDER_API_KEY', ctx.byteKey], ['COPILOT_MODEL', ctx.modelAlias]],
      instructions: ['GitHub Copilot BYOK reads COPILOT_PROVIDER_BASE_URL + COPILOT_PROVIDER_API_KEY + COPILOT_MODEL.'],
    }),
  },
  {
    key: 'copilot-cli',
    aliases: [],
    title: 'GitHub Copilot CLI (BYOK)',
    compat: 'openai',
    build: (ctx) => ({
      env: [['COPILOT_PROVIDER_BASE_URL', `${ctx.baseUrl}/v1`], ['COPILOT_PROVIDER_API_KEY', ctx.byteKey], ['COPILOT_MODEL', ctx.modelAlias]],
      instructions: ['Copilot CLI BYOK reads COPILOT_PROVIDER_BASE_URL + COPILOT_PROVIDER_API_KEY + COPILOT_MODEL.'],
    }),
  },
  {
    key: 'qwen-code',
    aliases: ['qwen'],
    title: 'Qwen Code',
    compat: 'openai',
    build: (ctx) => ({
      env: openaiEnv(ctx),
      instructions: ['Qwen Code → set the OpenAI-compatible env vars below (DashScope compatible-mode style).'],
    }),
  },
  {
    key: 'kimi-cli',
    aliases: ['kimi'],
    title: 'Kimi CLI (Moonshot)',
    compat: 'anthropic',
    build: (ctx) => ({
      env: anthropicEnv(ctx),
      instructions: ['Kimi CLI honors ANTHROPIC_BASE_URL + ANTHROPIC_AUTH_TOKEN.'],
    }),
  },
  {
    key: 'gemini-cli',
    aliases: [],
    title: 'Gemini CLI',
    compat: 'openai',
    build: (ctx) => ({
      env: openaiEnv(ctx),
      instructions: ['Gemini CLI custom-endpoint support is limited; the OpenAI-compatible env below works where supported.'],
    }),
  },
  {
    key: 'openai',
    aliases: ['openai-sdk'],
    title: 'OpenAI SDK',
    compat: 'openai',
    build: (ctx) => ({
      env: openaiEnv(ctx),
      instructions: [
        'Python:',
        `  client = OpenAI(base_url="${ctx.baseUrl}/v1", api_key="${ctx.byteKey}")`,
        'JavaScript:',
        `  new OpenAI({ baseURL: "${ctx.baseUrl}/v1", apiKey: "${ctx.byteKey}" })`,
      ],
    }),
  },
  {
    key: 'anthropic',
    aliases: ['anthropic-sdk'],
    title: 'Anthropic SDK',
    compat: 'anthropic',
    build: (ctx) => ({
      env: anthropicEnv(ctx),
      instructions: [
        'Python:',
        `  client = Anthropic(base_url="${ctx.baseUrl}", auth_token="${ctx.byteKey}")`,
        'JavaScript:',
        `  new Anthropic({ baseURL: "${ctx.baseUrl}", authToken: "${ctx.byteKey}" })`,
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
