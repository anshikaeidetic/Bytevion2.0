import pc from 'picocolors'

import { ByteApi } from './api'
import { fmtNum, fmtUsd, maskKey, pct, sparkline } from './output'

const ANSI = /\x1b\[[0-9;]*m/g
const visLen = (s: string): number => s.replace(ANSI, '').length

const plainMode = (): boolean => Boolean(process.env.NO_COLOR) || process.env.BYTE_PLAIN === '1'

// Cyan→blue gradient wordmark. picocolors has no true gradient, so we step the letters
// across a cyan→blue ramp — a recognizable Byte signature that degrades to plain text.
export function wordmark(): string {
  const mark = `${pc.dim('›')}${pc.bold(pc.cyanBright('b'))}${pc.dim('_')}`
  if (plainMode()) return `${mark} BYTE`
  const ramp = [pc.cyanBright, pc.cyan, pc.blue, pc.blueBright]
  const name = 'BYTE'
    .split('')
    .map((ch, i) => pc.bold(ramp[i % ramp.length](ch)))
    .join('')
  return `${mark}  ${name}`
}

function box(lines: string[], pad = 2): string {
  const inner = Math.max(...lines.map(visLen))
  const horiz = '─'.repeat(inner + pad * 2)
  const body = lines.map((l) => `${pc.dim('│')}${' '.repeat(pad)}${l}${' '.repeat(inner - visLen(l) + pad)}${pc.dim('│')}`)
  return [pc.dim(`╭${horiz}╮`), ...body, pc.dim(`╰${horiz}╯`)].join('\n')
}

function withTimeout<T>(p: Promise<T>, ms: number): Promise<T | undefined> {
  return new Promise((resolve) => {
    const timer = setTimeout(() => resolve(undefined), ms)
    if (typeof (timer as any).unref === 'function') (timer as any).unref()
    p.then(
      (v) => {
        clearTimeout(timer)
        resolve(v)
      },
      () => {
        clearTimeout(timer)
        resolve(undefined)
      },
    )
  })
}

export interface HomeData {
  email?: string
  org?: string
  providers?: number
  models?: number
  byteKey?: string
  gateway?: 'healthy' | 'down' | 'unknown'
  savingsSeries: number[]
  savedTotal: number
  tokensTotal: number
  hitRate?: number
}

// Fetches everything bare `byte` shows, in parallel, each guarded by a short timeout so a
// slow or unreachable service never blocks the home screen — missing cells just render dim.
export async function loadHomeData(api: ByteApi, byteKey: string | undefined, fallbackId: string): Promise<HomeData> {
  const [me, provs, usage, health] = await Promise.all([
    withTimeout<any>(api.me(), 4000),
    withTimeout<any>(api.providersList(), 4000),
    withTimeout<any>(api.usage('day'), 4000),
    withTimeout<any>(api.health(), 3000),
  ])

  const conns: any[] = provs?.connections ?? (Array.isArray(provs) ? provs : [])
  const models = conns.reduce((a, c) => a + (Number(c.models ?? c.model_count ?? 0) || 0), 0)
  const series: any[] = usage?.series ?? []
  const num = (v: unknown): number => {
    const n = typeof v === 'number' ? v : Number(v)
    return Number.isFinite(n) ? n : 0
  }
  const requests = series.reduce((a, p) => a + num(p.requests), 0)
  const cached = series.reduce((a, p) => a + num(p.cached), 0)

  return {
    email: me?.user?.email,
    org: me?.org?.name ?? me?.user?.org_name,
    providers: conns.length || undefined,
    models: models || undefined,
    byteKey,
    // The control plane reports a ready gateway as status:"ready" (and mirrors it in
    // health.gateway). Accept "ready"/"ok"/ok so a healthy gateway is never shown as down.
    gateway: health
      ? health.status === 'ready' || health.status === 'ok' || health.gateway === 'ready' || health.gateway === 'ok' || health.ok
        ? 'healthy'
        : 'down'
      : 'unknown',
    savingsSeries: series.map((p) => num(p.savings_usd)),
    savedTotal: series.reduce((a, p) => a + num(p.savings_usd), 0),
    tokensTotal: series.reduce((a, p) => a + num(p.tokens_in) + num(p.tokens_out), 0),
    hitRate: requests > 0 ? cached / requests : undefined,
  }
}

export function renderHome(data: HomeData, signedIn: boolean): string {
  const dim = pc.dim
  const label = (s: string) => dim(s.padEnd(10))
  const dash = dim('—')

  const gatewayDot =
    data.gateway === 'healthy' ? `${pc.green('●')} healthy` : data.gateway === 'down' ? `${pc.red('●')} unreachable` : dim('● unknown')

  const lines: string[] = [
    `${wordmark()}${' '.repeat(6)}${dim('optimization gateway')}`,
    '',
    `${label('Account')}${signedIn ? `${data.email ?? 'you'}${data.org ? `  ${dim('·')}  ${data.org}` : ''}` : pc.yellow('not signed in')}`,
    `${label('Providers')}${data.providers ? `${data.providers} connected${data.models ? `  ${dim('·')}  ${data.models} models` : ''}` : dash}`,
    `${label('Byte key')}${data.byteKey ? pc.cyan(maskKey(data.byteKey)) : dash}`,
    `${label('Gateway')}${gatewayDot}`,
  ]

  if (data.savingsSeries.some((v) => v > 0) || data.savedTotal > 0) {
    const spark = sparkline(data.savingsSeries, plainMode())
    const summary = `${pc.green(fmtUsd(data.savedTotal))} saved  ${dim('·')}  ${fmtNum(data.tokensTotal)} tokens${
      data.hitRate !== undefined ? `  ${dim('·')}  ${pct(data.hitRate)} cache hits` : ''
    }`
    lines.push('', `${label('7-day')}${pc.cyan(spark)}  ${summary}`)
  }

  return box(lines)
}
