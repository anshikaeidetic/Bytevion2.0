import { homedir } from 'node:os'
import { join } from 'node:path'

import { appendCodexToml, BYTE_TOML_UNPATCHABLE, patchCodexToml } from './config-formats'
import { codexConfigPath, zedSettingsPath } from './paths'

export type Compat = 'openai' | 'anthropic'

export interface IntegrationContext {
  baseUrl: string
  byteKey: string
  modelAlias: string
}

export interface SettingsFile {
  path: string
  // Native format of the target config. Defaults to JSON; Codex/gptme use TOML; Continue/
  // Goose/aider/mods/aichat use YAML. Each format round-trips through config-formats with a
  // lossy guard: when a parse → re-emit of the existing file is not byte-stable (e.g. it has
  // comments the writer would drop), the writer refuses and the caller prints manual steps,
  // never clobbering. dotenv/other configs still surface manual instructions (no settingsFile).
  format?: 'json' | 'toml' | 'yaml'
  apply: (existing: any) => any
  // Optional structure-preserving writer that edits the RAW existing text in place instead
  // of parse → apply → re-serialize. Used by Codex's config.toml so a user's comments,
  // ordering, and any TOML construct the tiny parser does not model survive verbatim.
  // Returns the new text plus the parsed view the verifier reads back, or null when the file
  // cannot be patched unambiguously (the caller then prints manual steps, never clobbering).
  applyRaw?: (rawText: string) => { text: string; parsed: unknown } | null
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
  // --- contract metadata for the integrator/verifier (purely additive) ---
  // Dotted path of the key the writer sets in the target config, so a verifier can
  // confirm the wire landed without re-parsing the build() output (e.g. for codex:
  // ['model_providers', 'byte', 'base_url']).
  verifyPath?: string[]
  // Extracts the effective Byte endpoint this tool will call from a parsed config object,
  // so `integrate --status`/health can confirm the config points at the right gateway.
  endpointFrom?: (cfg: any) => string | undefined
  // --- disconnect metadata (purely additive) ---
  // Declares how `bytevion disconnect` reverses this writer's on-disk change. Writers that
  // use a named `byte` sub-table (codex/opencode/zed/mods) need nothing here - disconnect
  // derives that shape from verifyPath. FLAT-KEY and ARRAY-ENTRY writers (aider/goose/gptme/
  // continue/pearai/aichat) declare their shape so disconnect can strip Byte cleanly without
  // ever destroying a user's own keys (see lib/disconnect stripByteBlock).
  strip?: StripDescriptor
}

// How `bytevion disconnect` removes the Byte contribution from one tool's config.
export interface StripDescriptor {
  // A set of flat keys Byte wrote together as a UNIT (e.g. aider openai-api-base + openai-api-key
  // + model; goose GOOSE_PROVIDER + GOOSE_MODEL + OPENAI_HOST; gptme env.OPENAI_BASE_URL +
  // env.OPENAI_API_KEY). `container` is where they live: the config root or its `env` sub-table.
  // `sentinel` is the one key whose VALUE identifies the block as Byte's; disconnect only removes
  // the unit when the on-disk sentinel value equals what Byte wrote, so a user's own pre-Byte
  // values (a generic OPENAI_API_KEY/OPENAI_BASE_URL they set themselves) are never destroyed.
  flatUnit?: { container: 'root' | 'env'; keys: string[]; sentinel: string }
  // An ARRAY writer: Byte appends one mapping entry to a top-level list (continue/pearai models[],
  // aichat clients[]). `arrayKey` is the list key; `identity` recognizes Byte's entry by a stable,
  // model-INDEPENDENT property (so re-wiring with a new --model updates in place and disconnect
  // removes every Byte entry, never a user's own).
  array?: { arrayKey: string; identity: (entry: any) => boolean }
  // Top-level pointer keys that may reference Byte and must be cleared on disconnect even when
  // the file is kept for another provider (e.g. opencode `model: "byte/..."`, aider `model:
  // "openai/..."`). Each pointer is cleared only when its value starts with one of `prefixes`.
  modelPointers?: Array<{ key: string; prefixes: string[] }>
}

// Mask a secret for on-screen display: keep a short recognizable prefix + suffix and elide the
// middle, so a key in scrollback / shell history / a screen-share is not the live secret. The
// `'byte'` placeholder (used when no real key is available) and any short/empty value pass
// through unchanged so dry/manual output stays readable.
export function maskKey(key: string): string {
  if (!key || key === 'byte' || key.length <= 12) return key
  return `${key.slice(0, 8)}...${key.slice(-4)}`
}

// --- stable, model-independent identities for the array writers (continue/pearai/aichat) ---
// Used BOTH to dedupe on re-wire (update in place, never append a 2nd stale entry) and to find
// Byte's entry on disconnect. They also match the legacy model-bearing names the old writers
// produced, so a re-wire/disconnect cleans up entries written by earlier CLI versions too.
export function isByteContinueModel(m: any): boolean {
  if (!m || typeof m !== 'object' || m.provider !== 'openai') return false
  return m.name === 'Byte' || (typeof m.name === 'string' && /^Byte\b/.test(m.name))
}

export function isBytePearModel(m: any): boolean {
  if (!m || typeof m !== 'object' || m.provider !== 'openai') return false
  return m.title === 'Byte' || (typeof m.title === 'string' && /^byte\//i.test(m.title))
}

export function isByteAichatClient(c: any): boolean {
  return Boolean(c) && typeof c === 'object' && c.type === 'openai-compatible' && c.name === 'byte'
}

const openaiEnv = (ctx: IntegrationContext): Array<[string, string]> => [
  ['OPENAI_BASE_URL', `${ctx.baseUrl}/v1`],
  ['OPENAI_API_KEY', ctx.byteKey],
]
const anthropicEnv = (ctx: IntegrationContext): Array<[string, string]> => [
  ['ANTHROPIC_BASE_URL', ctx.baseUrl],
  ['ANTHROPIC_AUTH_TOKEN', ctx.byteKey],
]
// Claude Code: also pin the primary + small/fast model to the managed alias so the harness
// selects a Byte-resolvable model instead of its built-in Anthropic default (which would never
// route through Byte's optimizers).
const claudeCodeEnv = (ctx: IntegrationContext): Array<[string, string]> => [
  ...anthropicEnv(ctx),
  ['ANTHROPIC_MODEL', ctx.modelAlias],
  ['ANTHROPIC_SMALL_FAST_MODEL', ctx.modelAlias],
]

// Shared config-dir helpers so new entries and detect.ts agree on locations.
const xdg = (): string => process.env.XDG_CONFIG_HOME || join(homedir(), '.config')
const xdgJoin = (...parts: string[]): string => join(xdg(), ...parts)

const INTEGRATIONS: Integration[] = [
  {
    key: 'claude-code',
    aliases: ['claudecode', 'claude'],
    title: 'Claude Code',
    compat: 'anthropic',
    verifyPath: ['env', 'ANTHROPIC_BASE_URL'],
    endpointFrom: (cfg) => cfg?.env?.ANTHROPIC_BASE_URL,
    // Flat-key writer under [env]: ANTHROPIC_BASE_URL + ANTHROPIC_AUTH_TOKEN. ANTHROPIC_BASE_URL
    // is the sentinel so disconnect removes the pair only when it still points at Byte's gateway,
    // never destroying a user's own real Anthropic base-url/token they had set there.
    strip: { flatUnit: { container: 'env', keys: ['ANTHROPIC_BASE_URL', 'ANTHROPIC_AUTH_TOKEN', 'ANTHROPIC_MODEL', 'ANTHROPIC_SMALL_FAST_MODEL'], sentinel: 'ANTHROPIC_BASE_URL' } },
    build: (ctx) => ({
      env: claudeCodeEnv(ctx),
      instructions: [
        'Claude Code reads ANTHROPIC_BASE_URL + ANTHROPIC_AUTH_TOKEN (env or ~/.claude/settings.json).',
        `Pins ANTHROPIC_MODEL + ANTHROPIC_SMALL_FAST_MODEL to ${ctx.modelAlias} so Byte selects the model.`,
        'Set the env vars below (or use --write), then start Claude Code.',
      ],
      settingsFile: {
        path: join(homedir(), '.claude', 'settings.json'),
        apply: (existing) => ({
          ...(existing && typeof existing === 'object' ? existing : {}),
          env: { ...(existing?.env ?? {}), ANTHROPIC_BASE_URL: ctx.baseUrl, ANTHROPIC_AUTH_TOKEN: ctx.byteKey, ANTHROPIC_MODEL: ctx.modelAlias, ANTHROPIC_SMALL_FAST_MODEL: ctx.modelAlias },
        }),
      },
    }),
  },
  {
    key: 'codex',
    aliases: ['codex-cli', 'openai-codex'],
    title: 'Codex CLI',
    compat: 'openai',
    verifyPath: ['model_providers', 'byte', 'base_url'],
    endpointFrom: (cfg) => cfg?.model_providers?.byte?.base_url,
    build: (ctx) => ({
      env: [['BYTE_API_KEY', ctx.byteKey]],
      instructions: [
        `Wires the "byte" provider in ${codexConfigPath()} (model: ${ctx.modelAlias}).`,
        'Export BYTE_API_KEY (above) so Codex reads it via env_key.',
      ],
      settingsFile: {
        path: codexConfigPath(),
        format: 'toml',
        // Structure-preserving writer: edit the raw config.toml in place so comments,
        // ordering, arrays, and other tables survive byte-for-byte. When in-place patching
        // is ambiguous, the append writer takes over (root keys set in the root region, byte
        // table appended at EOF - both always-valid TOML). Null only when even that is
        // unsafe (an existing byte table), so the caller prints manual steps.
        applyRaw: (rawText) => {
          const input = { baseUrl: ctx.baseUrl, alias: ctx.modelAlias }
          const res = patchCodexToml(rawText, input)
          if (res !== BYTE_TOML_UNPATCHABLE) return res
          const appended = appendCodexToml(rawText, input)
          return appended === BYTE_TOML_UNPATCHABLE ? null : appended
        },
        // Retained for the registry contract tests and any non-raw caller. The raw writer
        // above is what `integrate --write`/--dry-run use for the on-disk file.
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
    verifyPath: ['provider', 'byte', 'options', 'baseURL'],
    endpointFrom: (cfg) => cfg?.provider?.byte?.options?.baseURL,
    // The named `byte` provider table is stripped from verifyPath; ALSO clear the dangling
    // top-level `model: "byte/..."` pointer when the file is kept for another provider, so
    // opencode does not try to resolve a model that points at the just-removed provider.
    strip: { modelPointers: [{ key: 'model', prefixes: ['byte/'] }] },
    build: (ctx) => {
      // Zero-friction: the literal key lands in the 0600 config so opencode works
      // immediately - no shell export step. Dry/manual runs (placeholder key) keep the
      // {env:...} form so a secret never lands in scrollback-able instructions.
      const literalKey = ctx.byteKey && ctx.byteKey !== 'byte'
      return {
        env: literalKey ? [] : [['BYTE_API_KEY', ctx.byteKey]],
        instructions: literalKey
          ? [`Wires the "byte" provider in ~/.config/opencode/opencode.json (model: byte/${ctx.modelAlias}).`, 'Ready - run: opencode']
          : [
              `Wires the "byte" provider in ~/.config/opencode/opencode.json (model: byte/${ctx.modelAlias}).`,
              'Export BYTE_API_KEY (above) so opencode can read {env:BYTE_API_KEY}.',
            ],
        settingsFile: {
          path: join(homedir(), '.config', 'opencode', 'opencode.json'),
          apply: (existing: any) => {
            const cfg = existing && typeof existing === 'object' ? existing : {}
            const provider = { ...(cfg.provider ?? {}) }
            const byte = provider.byte ?? {}
            provider.byte = {
              npm: '@ai-sdk/openai-compatible',
              name: 'Byte',
              ...byte,
              options: { ...(byte.options ?? {}), baseURL: `${ctx.baseUrl}/v1`, apiKey: literalKey ? ctx.byteKey : '{env:BYTE_API_KEY}' },
              models: { ...(byte.models ?? {}), [ctx.modelAlias]: { name: ctx.modelAlias } },
            }
            return { $schema: cfg.$schema ?? 'https://opencode.ai/config.json', ...cfg, provider, model: `byte/${ctx.modelAlias}` }
          },
        },
      }
    },
  },
  {
    key: 'crush',
    aliases: [],
    title: 'Crush',
    compat: 'openai',
    verifyPath: ['providers', 'byte', 'base_url'],
    endpointFrom: (cfg) => cfg?.providers?.byte?.base_url,
    build: (ctx) => {
      const literalKey = ctx.byteKey && ctx.byteKey !== 'byte'
      return {
        env: literalKey ? [] : [['BYTE_API_KEY', ctx.byteKey]],
        instructions: [
          `Wires the "byte" provider in ~/.config/crush/crush.json (openai-compat, model ${ctx.modelAlias}).`,
          'Ready - run: crush, then /model to pick Byte.',
        ],
        settingsFile: {
          path: join(homedir(), '.config', 'crush', 'crush.json'),
          apply: (existing: any) => {
            const cfg = existing && typeof existing === 'object' ? existing : {}
            const providers = { ...(cfg.providers ?? {}) }
            const byte = providers.byte ?? {}
            const models = Array.isArray(byte.models) ? byte.models.filter((m: any) => m?.id !== ctx.modelAlias) : []
            providers.byte = {
              ...byte,
              type: 'openai-compat',
              name: 'Byte',
              base_url: `${ctx.baseUrl}/v1`,
              api_key: literalKey ? ctx.byteKey : '$BYTE_API_KEY',
              models: [...models, { id: ctx.modelAlias, name: ctx.modelAlias }],
            }
            return { $schema: cfg.$schema ?? 'https://charm.land/crush.json', ...cfg, providers }
          },
        },
      }
    },
  },
  {
    key: 'droid',
    aliases: ['factory'],
    title: 'Factory Droid',
    compat: 'openai',
    verifyPath: ['customModels'],
    endpointFrom: (cfg) => (Array.isArray(cfg?.customModels) ? cfg.customModels.find((m: any) => String(m?.displayName ?? '').startsWith('Byte'))?.baseUrl : undefined),
    strip: { array: { arrayKey: 'customModels', identity: (entry: any) => String(entry?.displayName ?? '').startsWith('Byte') } },
    build: (ctx) => {
      const literalKey = ctx.byteKey && ctx.byteKey !== 'byte'
      return {
        env: literalKey ? [] : [['BYTE_API_KEY', ctx.byteKey]],
        instructions: [
          `Adds a Byte BYOK model to ~/.factory/settings.json (model ${ctx.modelAlias}); keys stay local to the CLI.`,
          'Ready - run: droid, then /model to pick Byte.',
        ],
        settingsFile: {
          path: join(homedir(), '.factory', 'settings.json'),
          apply: (existing: any) => {
            const cfg = existing && typeof existing === 'object' ? existing : {}
            const models = Array.isArray(cfg.customModels) ? cfg.customModels.filter((m: any) => !String(m?.displayName ?? '').startsWith('Byte')) : []
            return {
              ...cfg,
              customModels: [
                ...models,
                {
                  model: ctx.modelAlias,
                  displayName: `Byte ${ctx.modelAlias}`,
                  baseUrl: `${ctx.baseUrl}/v1`,
                  apiKey: literalKey ? ctx.byteKey : '${BYTE_API_KEY}',
                  provider: 'generic-chat-completion-api',
                  maxOutputTokens: 16384,
                },
              ],
            }
          },
        },
      }
    },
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
    verifyPath: ['openai-api-base'],
    endpointFrom: (cfg) => cfg?.['openai-api-base'],
    // Flat-key writer: openai-api-base + openai-api-key (+ a model "openai/..." pointer). The
    // base is the sentinel - only remove the unit when it still equals Byte's gateway, so a
    // user's own pre-Byte openai-api-key is never destroyed.
    strip: {
      flatUnit: { container: 'root', keys: ['openai-api-base', 'openai-api-key'], sentinel: 'openai-api-base' },
      modelPointers: [{ key: 'model', prefixes: ['openai/'] }],
    },
    build: (ctx) => ({
      env: [['OPENAI_API_BASE', `${ctx.baseUrl}/v1`], ['OPENAI_API_KEY', ctx.byteKey]],
      instructions: [
        `Wires ${join(homedir(), '.aider.conf.yml')} (openai-api-base + openai-api-key, model openai/${ctx.modelAlias}).`,
        'Or export OPENAI_API_BASE + OPENAI_API_KEY (below) and run aider --model openai/' + ctx.modelAlias,
      ],
      settingsFile: {
        path: join(homedir(), '.aider.conf.yml'),
        format: 'yaml',
        apply: (existing) => {
          const cfg = existing && typeof existing === 'object' ? existing : {}
          return { ...cfg, 'openai-api-base': `${ctx.baseUrl}/v1`, 'openai-api-key': ctx.byteKey, model: `openai/${ctx.modelAlias}` }
        },
      },
    }),
  },
  {
    key: 'continue',
    aliases: ['continue-dev'],
    title: 'Continue.dev',
    compat: 'openai',
    verifyPath: ['models'],
    endpointFrom: (cfg) => (Array.isArray(cfg?.models) ? cfg.models.find((m: any) => isByteContinueModel(m))?.apiBase : undefined),
    strip: { array: { arrayKey: 'models', identity: isByteContinueModel } },
    build: (ctx) => ({
      env: [],
      instructions: [
        `Adds a Byte model to ${join(homedir(), '.continue', 'config.yaml')} (provider openai, model ${ctx.modelAlias}).`,
        'Open Continue afterwards and select the Byte model.',
      ],
      settingsFile: {
        path: join(homedir(), '.continue', 'config.yaml'),
        format: 'yaml',
        apply: (existing) => {
          const cfg = existing && typeof existing === 'object' ? existing : {}
          const models = Array.isArray(cfg.models) ? cfg.models.slice() : []
          // Stable, model-INDEPENDENT identity: a fixed name "Byte". Re-wiring with a new
          // --model updates this single entry in place (model + key + apiBase) instead of
          // appending a second stale entry that still carries the old key.
          const entry = { name: 'Byte', provider: 'openai', model: ctx.modelAlias, apiBase: `${ctx.baseUrl}/v1`, apiKey: ctx.byteKey }
          const idx = models.findIndex((m: any) => isByteContinueModel(m))
          if (idx >= 0) models[idx] = { ...models[idx], ...entry }
          else models.push(entry)
          return { ...cfg, models }
        },
      },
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
      instructions: ['Windsurf → custom/OpenAI-compatible model settings:', `  Base URL: ${ctx.baseUrl}/v1`, `  API Key:  ${ctx.byteKey}`, `  Model:    ${ctx.modelAlias}`],
    }),
  },
  {
    key: 'zed',
    aliases: [],
    title: 'Zed',
    compat: 'openai',
    verifyPath: ['language_models', 'openai_compatible', 'byte', 'api_url'],
    endpointFrom: (cfg) => cfg?.language_models?.openai_compatible?.byte?.api_url,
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
    verifyPath: ['OPENAI_HOST'],
    endpointFrom: (cfg) => cfg?.OPENAI_HOST,
    // Flat-key writer: GOOSE_PROVIDER + GOOSE_MODEL + OPENAI_HOST. The advisory OPENAI_API_KEY
    // is read from the keyring/env and is NEVER written into config.yaml, so it is deliberately
    // absent here - disconnect must not delete the user's own OPENAI_API_KEY. OPENAI_HOST is the
    // sentinel.
    strip: { flatUnit: { container: 'root', keys: ['GOOSE_PROVIDER', 'GOOSE_MODEL', 'OPENAI_HOST'], sentinel: 'OPENAI_HOST' } },
    build: (ctx) => ({
      // Goose reads the API key from its keyring or OPENAI_API_KEY; the host/provider/model
      // live in config.yaml. Goose appends the /v1 path itself, so OPENAI_HOST is the base.
      env: [['OPENAI_API_KEY', ctx.byteKey]],
      instructions: [
        `Wires ${xdgJoin('goose', 'config.yaml')} (provider openai, model ${ctx.modelAlias}, OPENAI_HOST=${ctx.baseUrl}).`,
        'Export OPENAI_API_KEY (below) or store it via `goose configure`, then run goose.',
      ],
      settingsFile: {
        path: xdgJoin('goose', 'config.yaml'),
        format: 'yaml',
        apply: (existing) => {
          const cfg = existing && typeof existing === 'object' ? existing : {}
          return { ...cfg, GOOSE_PROVIDER: 'openai', GOOSE_MODEL: ctx.modelAlias, OPENAI_HOST: ctx.baseUrl }
        },
      },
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
      env: [...openaiEnv(ctx), ['OPENAI_MODEL', ctx.modelAlias]],
      instructions: [`Qwen Code → set the OpenAI-compatible env vars below (OPENAI_MODEL pins ${ctx.modelAlias}).`],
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
      env: [...openaiEnv(ctx), ['OPENAI_MODEL', ctx.modelAlias]],
      instructions: [`Gemini CLI custom-endpoint support is limited; the OpenAI-compatible env below (OPENAI_MODEL pins ${ctx.modelAlias}) works where supported.`],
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
        `Pass model="${ctx.modelAlias}" on each request so Byte selects the model.`,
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

  // ===================== additional coding agents / CLIs =====================
  {
    key: 'plandex',
    aliases: ['pdx'],
    title: 'Plandex',
    compat: 'openai',
    build: (ctx) => ({
      env: [['OPENAI_API_BASE', `${ctx.baseUrl}/v1`], ['OPENAI_API_KEY', ctx.byteKey]],
      instructions: [
        'Plandex honors OPENAI_API_BASE + OPENAI_API_KEY for custom OpenAI-compatible endpoints.',
        'Set the env vars below, then `plandex new` and pick an OpenAI-compatible model.',
      ],
    }),
  },
  {
    key: 'gptme',
    aliases: [],
    title: 'gptme',
    compat: 'openai',
    verifyPath: ['env', 'OPENAI_BASE_URL'],
    endpointFrom: (cfg) => cfg?.env?.OPENAI_BASE_URL,
    // Flat-key writer under [env]: OPENAI_BASE_URL + OPENAI_API_KEY. OPENAI_BASE_URL is the
    // sentinel - disconnect removes the pair only when it still equals Byte's gateway URL, so a
    // user's own pre-Byte OPENAI_BASE_URL/OPENAI_API_KEY (a generic OpenAI config) survives.
    strip: { flatUnit: { container: 'env', keys: ['OPENAI_BASE_URL', 'OPENAI_API_KEY'], sentinel: 'OPENAI_BASE_URL' } },
    build: (ctx) => ({
      env: openaiEnv(ctx),
      instructions: [
        `Wires the [env] block in ${xdgJoin('gptme', 'config.toml')} (OPENAI_BASE_URL + OPENAI_API_KEY).`,
        `Run e.g. gptme --model openai/${ctx.modelAlias}`,
      ],
      settingsFile: {
        path: xdgJoin('gptme', 'config.toml'),
        format: 'toml',
        apply: (existing) => {
          const cfg = existing && typeof existing === 'object' ? existing : {}
          const env = { ...(cfg.env ?? {}), OPENAI_BASE_URL: `${ctx.baseUrl}/v1`, OPENAI_API_KEY: ctx.byteKey }
          return { ...cfg, env }
        },
      },
    }),
  },
  {
    key: 'shell-gpt',
    aliases: ['sgpt', 'shellgpt'],
    title: 'Shell GPT (sgpt)',
    compat: 'openai',
    verifyPath: ['API_BASE_URL'],
    endpointFrom: (cfg) => cfg?.API_BASE_URL,
    build: (ctx) => ({
      env: [['OPENAI_API_KEY', ctx.byteKey], ['API_BASE_URL', `${ctx.baseUrl}/v1`]],
      instructions: [
        `Shell GPT reads ${xdgJoin('shell_gpt', '.sgptrc')}. Set:`,
        `  API_BASE_URL=${ctx.baseUrl}/v1`,
        `  OPENAI_API_KEY=${ctx.byteKey}`,
        `  DEFAULT_MODEL=${ctx.modelAlias}`,
        'or export the env vars below before running sgpt.',
      ],
    }),
  },
  {
    key: 'llm',
    aliases: ['llm-simonw', 'datasette-llm'],
    title: 'LLM (Simon Willison)',
    compat: 'openai',
    verifyPath: ['api_base'],
    endpointFrom: (cfg) => (Array.isArray(cfg) ? cfg[0]?.api_base : cfg?.api_base),
    build: (ctx) => ({
      env: [['OPENAI_API_KEY', ctx.byteKey]],
      instructions: [
        `Add a model to ${xdgJoin('io.datasette.llm', 'extra-openai-models.yaml')}:`,
        `  - model_id: byte-${ctx.modelAlias}`,
        `    model_name: ${ctx.modelAlias}`,
        `    api_base: "${ctx.baseUrl}/v1"`,
        `    api_key_name: byte`,
        'Then: llm keys set byte   (paste the Byte key) and run with -m byte-' + ctx.modelAlias,
      ],
    }),
  },
  {
    key: 'mods',
    aliases: [],
    title: 'mods (Charm)',
    compat: 'openai',
    verifyPath: ['apis', 'byte', 'base-url'],
    endpointFrom: (cfg) => cfg?.apis?.byte?.['base-url'],
    build: (ctx) => ({
      env: [['BYTE_API_KEY', ctx.byteKey]],
      instructions: [
        `Wires the "byte" API in ${xdgJoin('mods', 'mods.yml')} (base-url ${ctx.baseUrl}/v1, model ${ctx.modelAlias}).`,
        'Export BYTE_API_KEY (below) and run: mods -a byte -m ' + ctx.modelAlias,
      ],
      settingsFile: {
        path: xdgJoin('mods', 'mods.yml'),
        format: 'yaml',
        apply: (existing) => {
          const cfg = existing && typeof existing === 'object' ? existing : {}
          const apis = { ...(cfg.apis ?? {}) }
          const byte = apis.byte ?? {}
          apis.byte = {
            ...byte,
            'base-url': `${ctx.baseUrl}/v1`,
            'api-key-env': 'BYTE_API_KEY',
            models: { ...(byte.models ?? {}), [ctx.modelAlias]: { aliases: ['byte'] } },
          }
          return { ...cfg, apis }
        },
      },
    }),
  },
  {
    key: 'fabric',
    aliases: [],
    title: 'Fabric',
    compat: 'openai',
    verifyPath: ['OPENAI_BASE_URL'],
    endpointFrom: (cfg) => cfg?.OPENAI_BASE_URL,
    build: (ctx) => ({
      env: openaiEnv(ctx),
      instructions: [
        `Fabric reads ${xdgJoin('fabric', '.env')}. Set OPENAI_API_KEY and OPENAI_BASE_URL there,`,
        `  OPENAI_BASE_URL=${ctx.baseUrl}/v1`,
        `  OPENAI_API_KEY=${ctx.byteKey}`,
        'or export the env vars below, then run e.g. fabric -m ' + ctx.modelAlias,
      ],
    }),
  },
  {
    key: 'chatblade',
    aliases: [],
    title: 'Chatblade',
    compat: 'openai',
    build: (ctx) => ({
      env: [['OPENAI_API_BASE', `${ctx.baseUrl}/v1`], ['OPENAI_API_KEY', ctx.byteKey]],
      instructions: ['Chatblade honors OPENAI_API_BASE + OPENAI_API_KEY. Set the env vars below, then run chatblade.'],
    }),
  },
  {
    key: 'cody-cli',
    aliases: ['sourcegraph-cody', 'sourcegraph-cody-cli'],
    title: 'Cody CLI (Sourcegraph)',
    compat: 'openai',
    build: (ctx) => ({
      env: [],
      instructions: [
        'Cody CLI (enterprise) → site config modelConfiguration with an openaicompatible provider:',
        `  serverSideConfig endpoint: ${ctx.baseUrl}/v1, accessToken: ${ctx.byteKey}`,
      ],
    }),
  },
  {
    key: 'tabnine',
    aliases: [],
    title: 'Tabnine',
    compat: 'openai',
    build: (ctx) => ({
      env: [],
      instructions: [
        'Tabnine (Enterprise BYOM) → Settings → Models → OpenAI-compatible endpoint:',
        `  Base URL: ${ctx.baseUrl}/v1, API Key: ${ctx.byteKey}, Model: ${ctx.modelAlias}`,
      ],
    }),
  },
  {
    key: 'refact',
    aliases: ['refact-ai'],
    title: 'Refact.ai',
    compat: 'openai',
    build: (ctx) => ({
      env: [],
      instructions: [
        'Refact → Settings → add a custom OpenAI-compatible provider:',
        `  endpoint: ${ctx.baseUrl}/v1, api key: ${ctx.byteKey}, model: ${ctx.modelAlias}`,
      ],
    }),
  },
  {
    key: 'pieces',
    aliases: ['pieces-cli'],
    title: 'Pieces',
    compat: 'openai',
    build: (ctx) => ({
      env: [],
      instructions: [
        'Pieces → Copilot → Custom model (OpenAI-compatible):',
        `  Base URL: ${ctx.baseUrl}/v1, API Key: ${ctx.byteKey}, Model: ${ctx.modelAlias}`,
      ],
    }),
  },
  {
    key: 'mentat',
    aliases: [],
    title: 'Mentat',
    compat: 'openai',
    build: (ctx) => ({
      env: [['OPENAI_API_BASE', `${ctx.baseUrl}/v1`], ['OPENAI_API_KEY', ctx.byteKey]],
      instructions: ['Mentat honors OPENAI_API_BASE + OPENAI_API_KEY (or ~/.mentat/.env). Set the env vars below, then run mentat.'],
    }),
  },
  {
    key: 'sweep',
    aliases: [],
    title: 'Sweep',
    compat: 'openai',
    build: (ctx) => ({
      env: [['OPENAI_API_BASE', `${ctx.baseUrl}/v1`], ['OPENAI_API_KEY', ctx.byteKey]],
      instructions: ['Sweep (self-hosted) → set OPENAI_API_BASE + OPENAI_API_KEY for its OpenAI-compatible backend (env vars below).'],
    }),
  },
  {
    key: 'amazon-q',
    aliases: ['q-cli', 'amazonq'],
    title: 'Amazon Q Developer CLI',
    compat: 'openai',
    build: (ctx) => ({
      env: [],
      instructions: [
        'Amazon Q CLI custom-model support is limited; where a BYOM/OpenAI-compatible endpoint is offered use:',
        `  Base URL: ${ctx.baseUrl}/v1, API Key: ${ctx.byteKey}, Model: ${ctx.modelAlias}`,
      ],
    }),
  },
  {
    key: 'jetbrains-ai',
    aliases: ['jetbrains', 'jetbrains-ai-assistant'],
    title: 'JetBrains AI Assistant',
    compat: 'openai',
    build: (ctx) => ({
      env: [],
      instructions: [
        'JetBrains AI Assistant → Settings → Models → add a custom OpenAI-compatible connection:',
        `  URL: ${ctx.baseUrl}/v1, API Key: ${ctx.byteKey}, Model: ${ctx.modelAlias}`,
      ],
    }),
  },
  {
    key: 'void',
    aliases: ['void-editor'],
    title: 'Void',
    compat: 'openai',
    build: (ctx) => ({
      env: [],
      instructions: [
        'Void → Settings → Providers → "OpenAI Compatible":',
        `  Base URL: ${ctx.baseUrl}/v1, API Key: ${ctx.byteKey}, Model: ${ctx.modelAlias}`,
      ],
    }),
  },
  {
    key: 'pearai',
    aliases: ['pear-ai'],
    title: 'PearAI',
    compat: 'openai',
    verifyPath: ['models'],
    endpointFrom: (cfg) => (Array.isArray(cfg?.models) ? cfg.models.find((m: any) => isBytePearModel(m))?.apiBase : undefined),
    strip: { array: { arrayKey: 'models', identity: isBytePearModel } },
    build: (ctx) => ({
      env: [],
      instructions: [
        `Adds an OpenAI-compatible model to ${join(homedir(), '.pearai', 'config.json')} (titled "Byte", model ${ctx.modelAlias}).`,
        'Open PearAI afterwards and select the Byte model.',
      ],
      settingsFile: {
        path: join(homedir(), '.pearai', 'config.json'),
        format: 'json',
        apply: (existing) => {
          const cfg = existing && typeof existing === 'object' ? existing : {}
          const models = Array.isArray(cfg.models) ? cfg.models.slice() : []
          // Stable, model-INDEPENDENT identity: a fixed title "Byte" (was "byte/<model>",
          // which appended a new stale entry on every model change). Update in place.
          const entry = { title: 'Byte', provider: 'openai', model: ctx.modelAlias, apiBase: `${ctx.baseUrl}/v1`, apiKey: ctx.byteKey }
          const idx = models.findIndex((m: any) => isBytePearModel(m))
          if (idx >= 0) models[idx] = { ...models[idx], ...entry }
          else models.push(entry)
          return { ...cfg, models }
        },
      },
    }),
  },
  {
    key: 'melty',
    aliases: [],
    title: 'Melty',
    compat: 'openai',
    build: (ctx) => ({
      env: [],
      instructions: [
        'Melty → Settings → custom OpenAI-compatible provider:',
        `  Base URL: ${ctx.baseUrl}/v1, API Key: ${ctx.byteKey}, Model: ${ctx.modelAlias}`,
      ],
    }),
  },
  {
    key: 'bolt-diy',
    aliases: ['bolt.diy', 'boltdiy'],
    title: 'bolt.diy',
    compat: 'openai',
    build: (ctx) => ({
      env: [['OPENAI_LIKE_API_BASE_URL', `${ctx.baseUrl}/v1`], ['OPENAI_LIKE_API_KEY', ctx.byteKey]],
      instructions: [
        'bolt.diy → use the "OpenAI Like" provider; set OPENAI_LIKE_API_BASE_URL + OPENAI_LIKE_API_KEY (.env.local or env below).',
        `  Then pick model ${ctx.modelAlias}.`,
      ],
    }),
  },
  {
    key: 'gpt-engineer',
    aliases: ['gpte'],
    title: 'GPT Engineer',
    compat: 'openai',
    build: (ctx) => ({
      env: [['OPENAI_API_BASE', `${ctx.baseUrl}/v1`], ['OPENAI_API_KEY', ctx.byteKey], ['MODEL_NAME', ctx.modelAlias]],
      instructions: ['GPT Engineer honors OPENAI_API_BASE + OPENAI_API_KEY (+ MODEL_NAME). Set the env vars below, then run gpte.'],
    }),
  },
  {
    key: 'smol-developer',
    aliases: ['smol-dev', 'smol'],
    title: 'smol developer',
    compat: 'openai',
    build: (ctx) => ({
      env: [['OPENAI_API_BASE', `${ctx.baseUrl}/v1`], ['OPENAI_API_KEY', ctx.byteKey]],
      instructions: ['smol developer honors OPENAI_API_BASE + OPENAI_API_KEY. Set the env vars below, then run the generator.'],
    }),
  },
  {
    key: 'librechat',
    aliases: [],
    title: 'LibreChat',
    compat: 'openai',
    build: (ctx) => ({
      env: [],
      instructions: [
        'LibreChat → add a custom endpoint in librechat.yaml under endpoints.custom:',
        '  - name: "Byte"',
        `    apiKey: "${ctx.byteKey}"`,
        `    baseURL: "${ctx.baseUrl}/v1"`,
        '    models:',
        '      default: ["' + ctx.modelAlias + '"]',
        '      fetch: true',
      ],
    }),
  },
  {
    key: 'litellm-proxy',
    aliases: ['litellm'],
    title: 'LiteLLM Proxy',
    compat: 'openai',
    build: (ctx) => ({
      env: [],
      instructions: [
        'LiteLLM proxy → add to config.yaml model_list:',
        '  - model_name: byte/' + ctx.modelAlias,
        '    litellm_params:',
        `      model: openai/${ctx.modelAlias}`,
        `      api_base: ${ctx.baseUrl}/v1`,
        `      api_key: ${ctx.byteKey}`,
      ],
    }),
  },

  // --- Neovim plugins (manual Lua config) ---
  {
    key: 'avante-nvim',
    aliases: ['avante', 'avante.nvim'],
    title: 'avante.nvim',
    compat: 'openai',
    build: (ctx) => ({
      env: [['OPENAI_API_KEY', ctx.byteKey]],
      instructions: [
        'avante.nvim → configure an openai-compatible vendor in your Lua setup:',
        '  provider = "byte",',
        '  vendors = { byte = {',
        `    __inherited_from = "openai", endpoint = "${ctx.baseUrl}/v1",`,
        `    model = "${ctx.modelAlias}", api_key_name = "OPENAI_API_KEY" } }`,
        'Export OPENAI_API_KEY (below) with your Byte key.',
      ],
    }),
  },
  {
    key: 'codecompanion-nvim',
    aliases: ['codecompanion', 'codecompanion.nvim'],
    title: 'codecompanion.nvim',
    compat: 'openai',
    build: (ctx) => ({
      env: [['OPENAI_API_KEY', ctx.byteKey]],
      instructions: [
        'codecompanion.nvim → add an openai_compatible adapter in your Lua setup:',
        '  adapters = { byte = function() return require("codecompanion.adapters").extend("openai_compatible", {',
        `    env = { url = "${ctx.baseUrl}", api_key = "OPENAI_API_KEY", chat_url = "/v1/chat/completions" },`,
        `    schema = { model = { default = "${ctx.modelAlias}" } } }) end }`,
        'Export OPENAI_API_KEY (below) with your Byte key.',
      ],
    }),
  },
  {
    key: 'gen-nvim',
    aliases: ['gen', 'gen.nvim'],
    title: 'gen.nvim',
    compat: 'openai',
    build: (ctx) => ({
      env: [['OPENAI_API_KEY', ctx.byteKey]],
      instructions: [
        'gen.nvim targets an Ollama-style host; point it at a local proxy or use an OpenAI-compatible fork:',
        `  Base URL: ${ctx.baseUrl}/v1, API Key: ${ctx.byteKey}, Model: ${ctx.modelAlias}`,
      ],
    }),
  },
  {
    key: 'aichat',
    aliases: ['sigoden-aichat'],
    title: 'AIChat',
    compat: 'openai',
    verifyPath: ['clients'],
    endpointFrom: (cfg) => (Array.isArray(cfg?.clients) ? cfg.clients.find((c: any) => isByteAichatClient(c))?.api_base : undefined),
    strip: { array: { arrayKey: 'clients', identity: isByteAichatClient } },
    build: (ctx) => ({
      env: [],
      instructions: [
        `Wires an "openai-compatible" byte client in ${xdgJoin('aichat', 'config.yaml')} (api_base ${ctx.baseUrl}/v1, model ${ctx.modelAlias}).`,
        'Then run: aichat -m byte:' + ctx.modelAlias,
      ],
      settingsFile: {
        path: xdgJoin('aichat', 'config.yaml'),
        format: 'yaml',
        apply: (existing) => {
          const cfg = existing && typeof existing === 'object' ? existing : {}
          const clients = Array.isArray(cfg.clients) ? cfg.clients.slice() : []
          const entry = { type: 'openai-compatible', name: 'byte', api_base: `${ctx.baseUrl}/v1`, api_key: ctx.byteKey, models: [{ name: ctx.modelAlias }] }
          const idx = clients.findIndex((c: any) => isByteAichatClient(c))
          if (idx >= 0) clients[idx] = { ...clients[idx], ...entry }
          else clients.push(entry)
          return { ...cfg, clients }
        },
      },
    }),
  },
  {
    key: 'tgpt',
    aliases: [],
    title: 'tgpt',
    compat: 'openai',
    build: (ctx) => ({
      env: [],
      instructions: [
        'tgpt → use the openai provider with a custom URL:',
        `  tgpt --provider openai --url ${ctx.baseUrl}/v1/chat/completions --key ${ctx.byteKey} --model ${ctx.modelAlias} "..."`,
      ],
    }),
  },
  {
    key: 'chatgpt-cli',
    aliases: ['kardolus-chatgpt-cli'],
    title: 'ChatGPT CLI (kardolus)',
    compat: 'openai',
    build: (ctx) => ({
      env: [['OPENAI_API_KEY', ctx.byteKey], ['OPENAI_URL', ctx.baseUrl]],
      instructions: [
        'ChatGPT CLI honors OPENAI_API_KEY + OPENAI_URL (or ~/.chatgpt-cli/config.yaml).',
        `  Set the env vars below, then: chatgpt --set-model ${ctx.modelAlias}`,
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
