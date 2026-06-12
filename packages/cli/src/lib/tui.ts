import path from 'node:path'
import { pathToFileURL } from 'node:url'

// CJS→ESM bridge for the Ink island. This file stays under src/lib (CommonJS) and is the ONLY
// thing the commands touch; the island itself lives under src/tui and is compiled separately to
// ESM (dist/tui). Like src/lib/ui.ts, a plain import() would be down-levelled to require() and
// blow up on ESM-only Ink, so we hide it behind `new Function`. Every entry point is
// fallback-first: ANY failure resolves to {status:'fallback'} and the caller drops to clack.
const importESM = new Function('s', 'return import(s)') as (s: string) => Promise<any>

// Resolve the island entry as an absolute file:// URL off this module's location. Both the
// CJS bridge (dist/lib/tui.js) and the island (dist/tui/index.js) live under dist/, so step up
// one level. pathToFileURL is MANDATORY on Windows — a bare path makes dynamic import throw
// ERR_UNSUPPORTED_ESM_URL_SCHEME.
function islandUrl(): string {
  return pathToFileURL(path.join(__dirname, '..', 'tui', 'index.js')).href
}

// Boundary types mirror src/tui/contract.ts structurally. The CJS project excludes src/tui/**,
// so we re-declare rather than import across the build boundary — the shapes must stay in sync.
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

// Gate: the Ink UI only takes over when we have a real, wide-enough, color-capable TTY on both
// ends and nobody opted out. Any miss (pipe, CI, narrow window, NO_COLOR, BYTE_PLAIN, the JSON
// flag) returns false and the caller stays on the existing clack path. Mirrors lib/tty.ts.
export function useInk(opts?: { json?: boolean }): boolean {
  return (
    Boolean(process.stdin.isTTY) &&
    Boolean(process.stdout.isTTY) &&
    (process.stdout.columns ?? 0) >= 80 &&
    !process.env.NO_COLOR &&
    !process.env.CI &&
    process.env.BYTE_PLAIN !== '1' &&
    process.env.BYTE_TUI !== '0' &&
    process.env.BYTE_NO_MENU !== '1' &&
    !opts?.json
  )
}

// Drop to 7-bit glyphs on legacy Windows consoles (conhost without Windows Terminal / WSL) and
// dumb terminals, where unicode block glyphs render as mojibake.
export function computeAscii(): boolean {
  return (
    (process.platform === 'win32' && !process.env.WT_SESSION && !process.env.WSL_DISTRO_NAME) ||
    process.env.TERM === 'dumb'
  )
}

export async function renderHomeIsland(props: HomeIslandProps): Promise<HomeResult> {
  try {
    const mod = await importESM(islandUrl())
    return (await mod.renderHome(props)) as HomeResult
  } catch {
    return { status: 'fallback' }
  }
}

export async function renderWizardIsland(props: WizardIslandProps): Promise<WizardResult> {
  try {
    const mod = await importESM(islandUrl())
    return (await mod.renderWizard(props)) as WizardResult
  } catch {
    return { status: 'fallback' }
  }
}

// --- dense live dashboard (`bytevion dash`) ---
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

export interface DashIslandProps {
  data: DashData
  ports: { refresh(): Promise<DashData> }
  plainColor: boolean
  ascii: boolean
  version: string
}

export type DashResult = { status: 'fallback' } | { status: 'exit' }

// --- dash cost burn-down helpers -------------------------------------------------------
// Running total of a per-bucket savings series → a cumulative "burn-down" curve. The dash
// sparkline renders this so it climbs as dollars are saved across the window. Non-finite
// entries read as 0 so a sparse bucket never breaks the curve. Empty in → empty out.
export function cumulative(series: number[]): number[] {
  let acc = 0
  return series.map((v) => {
    acc += Number.isFinite(v) ? v : 0
    return acc
  })
}

// Average dollars saved per request over the window. Guards a zero/absent request count so
// the rate is 0 rather than NaN/Infinity when nothing has run yet.
export function savingsRatePerReq(savedTotal: number, requests: number): number {
  if (!requests || !Number.isFinite(requests) || requests <= 0) return 0
  const saved = Number.isFinite(savedTotal) ? savedTotal : 0
  return saved / requests
}

export async function renderDashIsland(props: DashIslandProps): Promise<DashResult> {
  try {
    const mod = await importESM(islandUrl())
    return (await mod.renderDash(props)) as DashResult
  } catch {
    return { status: 'fallback' }
  }
}

// --- full-screen dashboard (`bytevion ui`) — boundary mirror of src/tui/contract.ts ----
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

export async function renderUiIsland(props: UiIslandProps): Promise<UiResult> {
  try {
    const mod = await importESM(islandUrl())
    return (await mod.renderUi(props)) as UiResult
  } catch {
    return { status: 'fallback' }
  }
}
