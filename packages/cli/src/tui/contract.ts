// The ONLY types that cross the CJS↔ESM boundary. Zero react/ink imports so this file can
// be referenced from both the CommonJS CLI and the ESM Ink island without dragging the UI
// runtime into the control path. Keep these structural — the bridge in src/lib/tui.ts mirrors
// them so neither side has to import the other across the build boundary.

export interface HomeData {
  email?: string
  org?: string
  providers?: number
  models?: number
  byteKeyMasked?: string
  gateway: 'healthy' | 'down' | 'unknown'
  savingsSeries: number[]
  savedTotal: number
  tokensTotal: number
  hitRate?: number
}

export interface HomeIslandProps {
  signedIn: boolean
  data: HomeData
  plainColor: boolean
  ascii: boolean
  version: string
}

export type HomeResult =
  | { status: 'fallback' }
  | { status: 'exit' }
  | { status: 'action'; commandId: string; argv: string[] }

export interface WizardPorts {
  signIn(): Promise<{ email?: string }>
  listProviders(): Promise<any[]>
  connectProvider(a: {
    id: string
    label: string
    baseUrl?: string
    apiKey: string
    mode: string
  }): Promise<{ status: 'connected' | 'saved' | 'failed'; models: any[]; connId?: number; error?: string }>
  rotateAndTest(connId: number, apiKey: string): Promise<{ models: any[]; error?: string }>
  enableModel(id: number): Promise<void>
  createByteKey(name: string, preset: string): Promise<{ key: string }>
  applyPreset(preset: string): Promise<void>
}

export interface ProviderPresetDTO {
  id: string
  label: string
  base_url: string
  gateway_mode: string
  advanced?: boolean
  custom?: boolean
  note?: string
}

export interface PresetCardDTO {
  value: string
  label: string
  hint: string
  blurb: string
}

export interface WizardIslandProps {
  plainColor: boolean
  ascii: boolean
  version: string
  initial: { signedIn: boolean; email?: string; byteKey?: string }
  ports: WizardPorts
  providerPresets: ProviderPresetDTO[]
  presetCards: PresetCardDTO[]
}

export interface WizardSummary {
  profile?: string
  model?: string
  provider: 'connected' | 'saved' | 'skipped' | 'failed'
  preset: string
  byteKeyCreated: boolean
  connect?: string
}

export type WizardResult =
  | { status: 'fallback' }
  | { status: 'cancelled' }
  | { status: 'done'; summary: WizardSummary }

export interface DashRequest {
  model: string
  status: string
  latencyMs: number
  tokens: number
  cache?: string
}

export interface DashLayer {
  label: string
  active: boolean
}

export interface DashData {
  email?: string
  org?: string
  gateway: 'healthy' | 'down' | 'unknown'
  mode?: string
  requests: number
  cacheHitRate: number
  savedTotal: number
  tokensTotal: number
  costTotal: number
  savingsSeries: number[]
  providers: number
  models: number
  recent: DashRequest[]
  layers: DashLayer[]
}

export interface DashPorts {
  refresh(): Promise<DashData>
}

export interface DashIslandProps {
  data: DashData
  ports: DashPorts
  plainColor: boolean
  ascii: boolean
  version: string
}

export type DashResult = { status: 'fallback' } | { status: 'exit' }

// --- full-screen dashboard (`bytevion ui`) ---------------------------------------------

export interface UiSummary {
  requests: number
  served: number
  discounted: number
  discountUsd: number
  bill: number
  savings: number
  wouldHavePaid: number
  tokensIn: number
  tokensOut: number
  contextTrimmed: number
}

export interface UiRequestRow {
  id: string
  when: string
  model: string
  status: string
  latencyMs: number
  tokens: number
  costUsd: number
  savedUsd: number
  provenance: string
}

export interface UiProviderRow {
  label: string
  mode: string
  models: number
  status: string
}

export interface UiCheck {
  name: string
  ok: boolean
  detail: string
}

export interface UiData {
  email?: string
  org?: string
  gateway: 'healthy' | 'down' | 'unknown'
  summary: UiSummary
  savingsSeries: number[]
  requests: UiRequestRow[]
  providers: UiProviderRow[]
  checks: UiCheck[]
}

export interface UiPorts {
  refreshSummary(): Promise<{ summary: UiSummary; savingsSeries: number[]; gateway: 'healthy' | 'down' | 'unknown' }>
  refreshRequests(): Promise<UiRequestRow[]>
  detailLines(id: string): Promise<string[]>
  runChecks(): Promise<UiCheck[]>
}

export interface UiIslandProps {
  data: UiData
  ports: UiPorts
  plainColor: boolean
  ascii: boolean
  version: string
}

export type UiResult = { status: 'fallback' } | { status: 'exit' }
