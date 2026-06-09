import { BaseCommand } from '../../base'
import { renderTable } from '../../lib/output'
import * as ui from '../../lib/ui'

// `bytevion bill` - render the CURRENT-PERIOD accrued bill from GET /api/v1/billing/bill.
//
// This module is also the single home for the Wave-4 BILLING render helpers that every
// economic surface (dash / usage / stats / metrics / explain / certificate) shares. Keeping
// them here (a command file we own) instead of a new lib module keeps the helper surface
// inside the owned scope while staying DRY; each helper is a PURE function over the JSON the
// backend emits, so the whole surface tests with NO server (see bill.test.ts) and a sparse /
// OLD-server payload still renders cleanly (`?? 0` / a default everywhere; never NaN/Infinity).
//
// HEADLINE SWITCH (Wave 4): BCUs (Byte Compute Units) become the primary unit billed; savings
// is demoted to a confidence-LABELLED proof number that stays shown + addressable. None of the
// existing savings_usd-family keys are removed or repurposed - we only ADD the revenue/BCU keys.

// --- coercion (defensive: a missing field is a clean 0, never NaN / Infinity / "-") ---

// Coerce any JSON-ish value to a finite number, else the supplied fallback (default 0). The
// mirror of the existing `byte_cost_usd ?? cost_usd` shielding: an OLD server that never sends
// the new field, or a null/garbage value, still renders as the neutral default.
export function num(value: unknown, fallback = 0): number {
  if (typeof value === 'number') return Number.isFinite(value) ? value : fallback
  const n = Number(value)
  return Number.isFinite(n) ? n : fallback
}

// First finite numeric among the candidates, else 0. Lets a reader prefer a new key but fall
// back to the legacy one (e.g. customer_bill_usd ?? byte_cost_usd) without repeating the guard.
export function firstNum(...candidates: unknown[]): number {
  for (const c of candidates) {
    if (c === undefined || c === null) continue
    if (typeof c === 'number' && Number.isFinite(c)) return c
    if (typeof c === 'string' && c.trim()) {
      const n = Number(c)
      if (Number.isFinite(n)) return n
    }
  }
  return 0
}

// --- the BCU / revenue ledger (real money, additive) as read off a request_out-shaped row ---

// The additive revenue/BCU fields the backend stamps on every request_out (and that the
// summary/bill endpoints echo). EVERY field is optional and read with a default so an OLD
// server (none of these present) degrades to a row of zeros rather than breaking the render.
export interface BillingFields {
  bcuTotal: number
  bcuFeeUsd: number
  customerBillUsd: number
  byteSupplierCostUsd: number
  passThroughUsd: number
  premiumUsd: number
  valueShareUsd: number
  confidenceScore: number
  confidenceState: string
  savingsStatus: string
  baselinePolicyVersion: number
  invoiceCurrency: string
  effectivePricePerMtok: number
}

// Pull the Wave-4 additive fields off any request_out-shaped object. The keys mirror the API
// CONTRACT exactly. `confidence_state` / `savings_status` / `invoice_currency` fall back to ''
// (rendered as a neutral label), numbers to 0. effective_price_per_mtok is read straight from
// the server (the contract computes it server-side and sends 0 when tokens==0).
export function extractBilling(row: Record<string, unknown> | undefined): BillingFields {
  const r = row ?? {}
  return {
    bcuTotal: num(r.bcu_total),
    bcuFeeUsd: num(r.bcu_fee_usd),
    customerBillUsd: num(r.customer_bill_usd),
    byteSupplierCostUsd: num(r.byte_supplier_cost_usd),
    passThroughUsd: num(r.pass_through_usd),
    premiumUsd: num(r.premium_usd),
    valueShareUsd: num(r.value_share_usd),
    confidenceScore: num(r.confidence_score),
    confidenceState: typeof r.confidence_state === 'string' ? r.confidence_state : '',
    savingsStatus: typeof r.savings_status === 'string' ? r.savings_status : '',
    baselinePolicyVersion: num(r.baseline_policy_version),
    invoiceCurrency: typeof r.invoice_currency === 'string' ? r.invoice_currency : '',
    effectivePricePerMtok: num(r.effective_price_per_mtok),
  }
}

// --- formatters (every one is total over a sparse/garbage input) ---

// A BCU count. BCUs are the headline unit, so they read as a plain grouped number with the
// "BCU" unit, e.g. "1,250 BCU". A missing/garbage value is a clean "0 BCU".
export function fmtBcu(value: unknown): string {
  const n = num(value)
  return `${Math.round(n).toLocaleString('en-US')} BCU`
}

// Effective price per million tokens. The CONTRACT sends 0 when tokens==0, so a 0 (or any
// non-finite) renders as a neutral "-", NEVER "$0.00" (which would falsely imply free) and
// NEVER NaN/Infinity. A real positive price renders as a 4dp dollar value with a /MTok suffix.
// `tokens`, when supplied, lets a caller render "-" on a zero-token row even if the server
// happened to send a stale non-zero price.
export function fmtPricePerMtok(value: unknown, tokens?: number): string {
  if (typeof tokens === 'number' && tokens <= 0) return '-'
  const n = num(value, Number.NaN)
  if (!Number.isFinite(n) || n <= 0) return '-'
  return `$${n.toFixed(4)}/MTok`
}

// Compute effective $/MTok defensively from a bill + token count, for a caller that has the
// pieces but no server-computed field. Mirrors the CONTRACT formula
// customer_bill_usd / ((tokens_in+tokens_out)/1e6) and returns 0 when tokens==0 (the contract's
// own sentinel for "render -"), so it never divides by zero.
export function effectivePricePerMtok(customerBillUsd: unknown, tokens: unknown): number {
  const bill = num(customerBillUsd)
  const tok = num(tokens)
  if (tok <= 0) return 0
  return bill / (tok / 1_000_000)
}

// A currency-aware money string. USD reads with the familiar "$" prefix; any other currency
// (the billing default is INR, plus international) reads as the amount followed by the ISO code,
// so an INR bill is never falsely dollar-signed. The amount is coerced defensively (a missing /
// garbage value is a clean "$0.0000" / "0.0000 <CUR>", never NaN). Small amounts keep 4dp so a
// sub-cent line item is still legible; >=1 uses 2dp.
export function fmtMoney(amount: unknown, currency: string): string {
  const n = num(amount)
  const body = n >= 1 || n <= -1 ? Math.abs(n).toFixed(2) : Math.abs(n).toFixed(4)
  const signed = n < 0 ? `-${body}` : body
  const cur = typeof currency === 'string' && currency.trim() ? currency.trim().toUpperCase() : 'USD'
  return cur === 'USD' ? `$${signed}` : `${signed} ${cur}`
}

// A confidence label: the STATE word (estimated | calibrated | stale) plus the 0..1 score as a
// percent. estimated/stale carry an honest caution; calibrated reads as trusted. An empty state
// (OLD server) folds to "estimated" - the most conservative reading - so a number is never shown
// as more trustworthy than it is.
export function confidenceLabel(state: unknown, score: unknown): string {
  const word = typeof state === 'string' && state.trim() ? state.trim() : 'estimated'
  const s = num(score)
  const pctText = `${Math.round(Math.max(0, Math.min(1, s)) * 100)}%`
  return `${word} (${pctText})`
}

// The color treatment for a confidence state: calibrated = ok (green), stale = warn (yellow),
// estimated/unknown = muted. Returned as a styling function so a caller can wrap any text.
export function confidenceTone(state: unknown): (s: string) => string {
  switch (String(state ?? '').toLowerCase()) {
    case 'calibrated':
      return ui.theme.ok
    case 'stale':
      return ui.theme.warn
    default:
      return ui.theme.muted
  }
}

// A savings_status label - the PROOF taxonomy from the contract:
//   verified    - both baseline + byte priced & dual-verified; the strongest claim.
//   sampled     - backed by a sampled CI over actuals; trustworthy but not exhaustive.
//   estimated   - a heuristic/cold-start estimate; shown, but flagged as soft.
//   unverified  - recorded but EXCLUDED from the proof (e.g. stale baseline); not a claim.
//   no_baseline - <2 verified models, so savings is forced 0 and not claimed.
// An empty/unknown status (OLD server) folds to "estimated" so a number is never over-claimed.
export function savingsStatusLabel(status: unknown): string {
  const s = String(status ?? '').toLowerCase()
  switch (s) {
    case 'verified':
      return 'verified'
    case 'sampled':
      return 'sampled'
    case 'estimated':
      return 'estimated'
    case 'unverified':
      return 'unverified'
    case 'no_baseline':
      return 'no baseline'
    default:
      return 'estimated'
  }
}

// The color treatment for a savings_status: verified = ok, sampled = accent, estimated = warn,
// unverified/no_baseline = muted (it is not a claim). Returned as a styling function.
export function savingsStatusTone(status: unknown): (s: string) => string {
  switch (String(status ?? '').toLowerCase()) {
    case 'verified':
      return ui.theme.ok
    case 'sampled':
      return ui.theme.accent
    case 'estimated':
      return ui.theme.warn
    default:
      return ui.theme.muted
  }
}

// True when a savings_status is one the proof actually STANDS BEHIND (verified or sampled). The
// confidence floor in the contract is "sampled-or-verified", so this is the surfacing gate for
// "this savings number is a claim" vs "this is an unverified/estimated figure, shown for context".
export function savingsIsClaimed(status: unknown): boolean {
  const s = String(status ?? '').toLowerCase()
  return s === 'verified' || s === 'sampled'
}

// --- the dashboard_summary / metrics_summary `revenue` block + confidence split ---

// The revenue block the summary endpoints return BESIDE the untouched savings_usd-family keys,
// plus the confidence split + effective_price_per_mtok the contract adds. EVERY field is read
// with a default so an OLD server (no `revenue` block at all) yields a zero-filled view and the
// BCU/bill lines render neutrally while the legacy savings/cost keys stay exactly as before.
export interface SummaryRevenue {
  passThroughUsd: number
  platformFeeUsd: number
  bcuFeeUsd: number
  premiumUsd: number
  valueShareUsd: number
  customerBillUsd: number
  grossBillingsUsd: number
  netRevenueUsd: number
  bcuTotal: number
  verifiedSavingsRequests: number
  sampledSavingsRequests: number
  estimatedSavingsRequests: number
  effectivePricePerMtok: number
}

// Read the revenue block + confidence split off a dashboard_summary / metrics_summary object.
// The `revenue` sub-object is authoritative for the money fields; the confidence split and
// effective_price_per_mtok may live on the summary root (per the contract) OR inside `revenue`,
// so we check both. bcu_total may not be in the block on older builds; it falls back to 0.
export function summaryRevenue(summary: Record<string, unknown> | undefined): SummaryRevenue {
  const s = summary ?? {}
  const rev = (s.revenue && typeof s.revenue === 'object' ? s.revenue : {}) as Record<string, unknown>
  return {
    passThroughUsd: num(rev.pass_through_usd),
    platformFeeUsd: num(rev.platform_fee_usd),
    bcuFeeUsd: num(rev.bcu_fee_usd),
    premiumUsd: num(rev.premium_usd),
    valueShareUsd: num(rev.value_share_usd),
    customerBillUsd: num(rev.customer_bill_usd),
    grossBillingsUsd: num(rev.gross_billings_usd),
    netRevenueUsd: num(rev.net_revenue_usd),
    bcuTotal: firstNum(rev.bcu_total, s.bcu_total),
    verifiedSavingsRequests: firstNum(s.verified_savings_requests, rev.verified_savings_requests),
    sampledSavingsRequests: firstNum(s.sampled_savings_requests, rev.sampled_savings_requests),
    estimatedSavingsRequests: firstNum(s.estimated_savings_requests, rev.estimated_savings_requests),
    effectivePricePerMtok: firstNum(s.effective_price_per_mtok, rev.effective_price_per_mtok),
  }
}

// --- the /api/v1/billing/bill payload (current period) ---

// The current-period bill the backend assembles from our immutable per-request customer_bill
// usage ledger. status is "accrued" (we metered it but Razorpay has not invoiced - the honest
// default when billing is inert) or "invoiced" (a Razorpay invoice exists). EVERY field is read
// with a default so a partial payload renders.
export interface BillPayload {
  pass_through_usd?: number
  bcu_fee_usd?: number
  platform_fee_usd?: number
  value_share_usd?: number
  customer_bill_usd?: number
  currency?: string
  status?: string
  razorpay_invoice_id?: string
  period?: string
}

// A normalized view of the bill, every numeric coerced and the status lowered, for rendering +
// testing without touching the command. `invoiced` is the boolean a reader uses to decide
// between the honest "accrued, not yet invoiced" line and a real invoice id.
export interface BillView {
  passThroughUsd: number
  bcuFeeUsd: number
  platformFeeUsd: number
  valueShareUsd: number
  customerBillUsd: number
  currency: string
  status: string
  invoiced: boolean
  razorpayInvoiceId: string
  period: string
}

export function billView(payload: BillPayload | undefined): BillView {
  const p = payload ?? {}
  const status = (typeof p.status === 'string' && p.status.trim() ? p.status : 'accrued').toLowerCase()
  return {
    passThroughUsd: num(p.pass_through_usd),
    bcuFeeUsd: num(p.bcu_fee_usd),
    platformFeeUsd: num(p.platform_fee_usd),
    valueShareUsd: num(p.value_share_usd),
    // The total is authoritative from the server; fall back to the sum of the parts only when
    // the server omitted it, so the line items always reconcile to the headline shown.
    customerBillUsd:
      p.customer_bill_usd !== undefined
        ? num(p.customer_bill_usd)
        : num(p.pass_through_usd) + num(p.bcu_fee_usd) + num(p.platform_fee_usd) + num(p.value_share_usd),
    currency: typeof p.currency === 'string' && p.currency.trim() ? p.currency : 'USD',
    status,
    invoiced: status === 'invoiced',
    razorpayInvoiceId: typeof p.razorpay_invoice_id === 'string' ? p.razorpay_invoice_id : '',
    period: typeof p.period === 'string' ? p.period : '',
  }
}

export default class Bill extends BaseCommand {
  static description =
    'Show the current billing period: the accrued bill assembled from your immutable per-request usage ledger (provider pass-through + Byte Compute Unit fee + platform fee + value-share). Honest by design: until Razorpay billing is configured the bill is ACCRUED (metered, not yet invoiced), never presented as a paid invoice.'

  static examples = ['<%= config.bin %> bill', '<%= config.bin %> bill --json']

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Bill)
    await this.requireToken(flags)
    const payload = (await this.api(flags).billingBill()) as BillPayload
    // --json returns the raw bill untouched so a machine consumer gets every field.
    if (this.jsonEnabled()) return payload

    this.renderBill(billView(payload))
    return payload
  }

  // The bill view: the four revenue line items, the customer-bill total, and an honest status
  // banner. When the bill is merely accrued (Razorpay inert), we say so plainly and never imply
  // a charge has been made; when invoiced, we surface the Razorpay invoice id.
  private renderBill(v: BillView): void {
    const money = (n: number): string => fmtMoney(n, v.currency)
    this.log('')
    const head = v.period ? `Bill - ${v.period}` : 'Bill (current period)'
    this.log(`  ${ui.theme.bold(head)}`)
    this.log('')
    this.log(
      renderTable(
        ['Line', 'Amount'],
        [
          ['Provider pass-through', money(v.passThroughUsd)],
          ['Byte Compute Unit fee', money(v.bcuFeeUsd)],
          ['Platform fee', money(v.platformFeeUsd)],
          ['Value-share', money(v.valueShareUsd)],
          ['Customer bill (total)', money(v.customerBillUsd)],
        ],
      ),
    )
    this.log('')
    if (v.invoiced) {
      const id = v.razorpayInvoiceId ? ` (${v.razorpayInvoiceId})` : ''
      this.log(`  ${ui.theme.ok(`Invoiced${id}`)}`)
    } else {
      this.log(`  ${ui.theme.warn('Accrued - billing not configured')}`)
      this.log(
        `  ${ui.theme.muted('This is your metered usage for the period, not an invoice. No charge has been made; it bills once Razorpay is enabled.')}`,
      )
    }
    this.log('')
  }
}
