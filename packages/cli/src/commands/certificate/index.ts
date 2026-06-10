import { BaseCommand } from '../../base'
import { fmtNum } from '../../lib/output'
import * as ui from '../../lib/ui'
import { fmtMoney, num } from '../bill'

// `bytevion certificate` - the savings CERTIFICATE from GET /api/v1/billing/certificate.
//
// This is the honest, signed proof artifact behind the savings number the dashboards surface:
// the SAMPLE SIZE the certificate rests on, the 95% confidence interval on the saved percent,
// the quality FLOOR the optimized lane had to clear, the traffic EXCLUDED from the claim (the
// unverified / no-baseline rows that are billed but not credited as proof), and the signed
// envelope head that binds it. The CLI renders + identifies it; it never computes the numbers.
//
// As with `bill`, the rendering is a set of PURE exported functions over the certificate payload
// the backend emits, so the whole view tests with NO server, and a sparse / OLD-server payload
// degrades to neutral dashes rather than NaN.

// A 95% confidence interval: the legacy [lo, hi] percent pair, or the object the backend sends
// ({mean_usd, low_usd, high_usd, half_width_usd} - USD bounds, null when n is too small).
export type Ci95 = [number, number] | { mean_usd?: number | null; low_usd?: number | null; high_usd?: number | null; half_width_usd?: number | null }

// The reporting period: the legacy preformatted string, or the {start, end} ISO pair the
// backend sends.
export type CertificatePeriod = string | { start?: string; end?: string }

// Excluded traffic: the legacy 0..1 share, or the per-reason count object the backend sends
// ({unverified, no_baseline, estimated, non_billable}).
export type ExcludedTraffic = number | Record<string, number>

// The signed envelope head that binds the certificate (we never print the full signature). The
// fields mirror the attestation envelope: schema, the payload hash head, and the key fingerprint.
export interface SignedEnvelope {
  schema_version?: string
  payload_sha256?: string
  key_fingerprint?: string
}

// The certificate document the backend signs. EVERY field is optional and read with a default so
// a partial payload renders. savings_ci95 is the CI on the savings; excluded_traffic is the
// traffic billed but NOT credited to the proof (unverified / no-baseline).
export interface CertificatePayload {
  period?: CertificatePeriod
  sample_size?: number
  savings_ci95?: Ci95
  quality_floor?: number | string
  excluded_traffic?: ExcludedTraffic
  signed_envelope?: SignedEnvelope
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

// A compact day for the period line ("Jun 1, 2026") parsed from an ISO timestamp without any
// timezone math: the certificate's period is a calendar statement, so the date PART is shown
// verbatim. A garbage value folds to '-'.
function fmtIsoDay(value: unknown): string {
  const m = typeof value === 'string' ? /^(\d{4})-(\d{2})-(\d{2})/.exec(value) : null
  if (!m) return '-'
  const month = MONTHS[Number(m[2]) - 1]
  if (!month) return '-'
  return `${month} ${Number(m[3])}, ${m[1]}`
}

// The reporting period line. The backend sends {start, end}; a preformatted string from an
// older server passes through; anything else is '-'.
export function fmtPeriod(period: unknown): string {
  if (typeof period === 'string' && period) return period
  if (period && typeof period === 'object') {
    const p = period as { start?: unknown; end?: unknown }
    const start = fmtIsoDay(p.start)
    const end = fmtIsoDay(p.end)
    if (start !== '-' || end !== '-') return `${start} - ${end}`
  }
  return '-'
}

// Render the savings 95% CI. The backend sends USD bounds ({low_usd, high_usd}, null bounds
// when the sample is too small for a CI); the legacy [lo, hi] percent pair still renders. A
// missing/garbage bound folds to a dash inside the bracket so a malformed CI is visibly
// incomplete, never a falsely-confident "[0.0%, 0.0%]".
export function fmtCi95(ci: unknown): string {
  if (Array.isArray(ci)) {
    if (ci.length < 2) return '[-, -]'
    const fmt = (v: unknown): string => (typeof v === 'number' && Number.isFinite(v) ? `${v.toFixed(1)}%` : '-')
    return `[${fmt(ci[0])}, ${fmt(ci[1])}]`
  }
  if (ci && typeof ci === 'object') {
    const c = ci as { low_usd?: unknown; high_usd?: unknown }
    const fmt = (v: unknown): string => (typeof v === 'number' && Number.isFinite(v) ? fmtMoney(v, 'USD') : '-')
    return `[${fmt(c.low_usd)}, ${fmt(c.high_usd)}]`
  }
  return '[-, -]'
}

// The quality floor the optimized lane had to clear. The backend may send a fraction (0..1), an
// already-percent number, or a STATE word (e.g. "held"); we render a number as a percent and a
// word verbatim, and a missing value as "-". Quality is the verifier's bar, never invented here.
export function fmtQualityFloor(value: unknown): string {
  if (value === undefined || value === null || value === '') return '-'
  if (typeof value === 'string') {
    const n = Number(value)
    if (!Number.isFinite(n)) return value
    return `${(n <= 1 ? n * 100 : n).toFixed(1)}%`
  }
  const n = num(value, Number.NaN)
  if (!Number.isFinite(n)) return '-'
  return `${(n <= 1 ? n * 100 : n).toFixed(1)}%`
}

// The excluded traffic line. The backend sends per-reason COUNTS ({unverified, no_baseline,
// estimated, non_billable}): rendered as the total plus the non-zero reasons. The legacy
// numeric share still renders as a percent (0..1 scales, already-percent passes through). A
// missing value is "-". This is the traffic billed but excluded from the savings claim, so
// showing it honestly is the whole point of the certificate.
export function fmtExcluded(value: unknown): string {
  if (value === undefined || value === null) return '-'
  if (typeof value === 'object' && !Array.isArray(value)) {
    const counts = Object.entries(value as Record<string, unknown>)
      .map(([reason, raw]) => [reason, num(raw, Number.NaN)] as const)
      .filter(([, n]) => Number.isFinite(n) && n >= 0)
    if (counts.length === 0) return '-'
    const total = counts.reduce((sum, [, n]) => sum + n, 0)
    const reasons = counts
      .filter(([, n]) => n > 0)
      .map(([reason, n]) => `${reason.replace(/_/g, ' ')} ${Math.round(n)}`)
      .join(', ')
    return reasons ? `${Math.round(total)} requests (${reasons})` : '0 requests'
  }
  const n = num(value, Number.NaN)
  if (!Number.isFinite(n)) return '-'
  return `${(n <= 1 ? n * 100 : n).toFixed(1)}%`
}

// The signature head line: the attestation that binds this exact certificate, identified by its
// key fingerprint + payload-hash head + schema. The full signature is NEVER printed. Mirrors the
// prove/plan signatureLine so the artifact reads consistently across surfaces.
export function signatureLine(envelope: SignedEnvelope | undefined): string {
  const s = envelope ?? {}
  const fp = typeof s.key_fingerprint === 'string' && s.key_fingerprint ? s.key_fingerprint : 'unsigned'
  const hashHead =
    typeof s.payload_sha256 === 'string' && s.payload_sha256 ? `${s.payload_sha256.slice(0, 16)}…` : '-'
  const schema = typeof s.schema_version === 'string' && s.schema_version ? s.schema_version : '-'
  return `key ${fp} · payload ${hashHead} · ${schema}`
}

// A normalized, render-ready view of the certificate. sampleSize is rounded; the rest are kept as
// formatted strings so a test can assert the exact display.
export interface CertificateView {
  period: string
  sampleSize: number
  savingsCi: string
  qualityFloor: string
  excludedTraffic: string
  signature: string
}

export function certificateView(payload: CertificatePayload | undefined): CertificateView {
  const p = payload ?? {}
  return {
    period: fmtPeriod(p.period),
    sampleSize: Math.round(num(p.sample_size)),
    savingsCi: fmtCi95(p.savings_ci95),
    qualityFloor: fmtQualityFloor(p.quality_floor),
    excludedTraffic: fmtExcluded(p.excluded_traffic),
    signature: signatureLine(p.signed_envelope),
  }
}

export default class Certificate extends BaseCommand {
  static description =
    'Show the savings certificate for the current period: the sample size behind the claim, the 95% confidence interval on the saved percent, the quality floor the optimized lane had to clear, the traffic excluded from the claim (billed but unverified / no-baseline), and the signed-envelope head that binds it. Bytevion measures it; the certificate states the uncertainty honestly.'

  static examples = ['<%= config.bin %> certificate', '<%= config.bin %> certificate --json']

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Certificate)
    await this.requireToken(flags)
    const payload = (await this.api(flags).billingCertificate()) as CertificatePayload
    // --json returns the raw signed certificate untouched so a machine consumer gets every byte.
    if (this.jsonEnabled()) return payload

    this.renderCertificate(certificateView(payload))
    return payload
  }

  // The certificate view: the headline period + sample size, the savings CI, the quality floor,
  // the excluded-traffic share, the signature head, and the honesty caveat. n and the CI are
  // ALWAYS shown so the saved-percent claim is never read without the uncertainty around it.
  private renderCertificate(v: CertificateView): void {
    this.log('')
    this.log(`  ${ui.theme.bold('Savings certificate')}   period ${v.period}`)
    this.log('')
    this.log(`  ${'Sample size'.padEnd(20)}${fmtNum(v.sampleSize)} requests`)
    this.log(`  ${'Savings 95% CI'.padEnd(20)}${v.savingsCi}`)
    this.log(`  ${'Quality floor'.padEnd(20)}${v.qualityFloor}`)
    this.log(`  ${'Excluded traffic'.padEnd(20)}${v.excludedTraffic}   ${ui.theme.muted('(billed, not credited to the claim)')}`)
    this.log(`  ${'Signature'.padEnd(20)}${ui.theme.muted(v.signature)}`)
    this.log('')
    this.log(
      `  ${ui.theme.muted('Bytevion\'s own measurement over your traffic, with the sample size and 95% CI stated. Unverified and no-baseline requests are billed but excluded from the savings claim.')}`,
    )
    this.log('')
  }
}
