import assert from 'node:assert/strict'
import { test } from 'node:test'

import {
  type BillPayload,
  billView,
  confidenceLabel,
  effectivePricePerMtok,
  extractBilling,
  firstNum,
  fmtBcu,
  fmtMoney,
  fmtPricePerMtok,
  num,
  savingsIsClaimed,
  savingsStatusLabel,
  summaryRevenue,
} from './index'

// `bytevion bill` + the shared Wave-4 billing renderers are PURE functions over the JSON the
// backend emits, so they test with NO server. The whole point of these tests is the BACKWARD-
// COMPAT + NEVER-WORSE contract: an OLD server (none of the new fields present), a null, or a
// garbage value must render a clean 0 / neutral label, NEVER NaN / Infinity / "$0.00 for free".

test('num coerces finite numbers, strings, and falls back on garbage', () => {
  assert.equal(num(2.5), 2.5)
  assert.equal(num('3.5'), 3.5)
  assert.equal(num(undefined), 0)
  assert.equal(num(null), 0)
  assert.equal(num('not a number'), 0)
  assert.equal(num(Number.NaN), 0)
  assert.equal(num(Infinity), 0)
  // A caller-supplied fallback is honored (used for the "render -" sentinel paths).
  assert.equal(num(undefined, Number.NaN), Number.NaN)
})

test('firstNum returns the first finite candidate, else 0', () => {
  assert.equal(firstNum(undefined, null, 5), 5)
  assert.equal(firstNum(0, 9), 0) // a real 0 wins over a later value
  assert.equal(firstNum(undefined, '7'), 7)
  assert.equal(firstNum(undefined, null), 0)
  assert.equal(firstNum(Number.NaN, Infinity, 'x'), 0)
})

test('fmtBcu renders a grouped BCU count, 0 on garbage (never NaN)', () => {
  assert.equal(fmtBcu(1250), '1,250 BCU')
  assert.equal(fmtBcu(0), '0 BCU')
  assert.equal(fmtBcu(undefined), '0 BCU')
  assert.equal(fmtBcu('not a number'), '0 BCU')
  assert.equal(fmtBcu(1250.7), '1,251 BCU') // rounded
})

test('fmtPricePerMtok renders "-" on zero/garbage and a 4dp price otherwise', () => {
  // The CONTRACT sends 0 when tokens==0; that must render "-", not "$0.00" (false "free").
  assert.equal(fmtPricePerMtok(0), '-')
  assert.equal(fmtPricePerMtok(undefined), '-')
  assert.equal(fmtPricePerMtok('garbage'), '-')
  assert.equal(fmtPricePerMtok(Infinity), '-')
  assert.equal(fmtPricePerMtok(Number.NaN), '-')
  assert.equal(fmtPricePerMtok(-1), '-') // a nonsensical negative is "-"
  assert.equal(fmtPricePerMtok(2.5), '$2.5000/MTok')
  assert.equal(fmtPricePerMtok(0.1234), '$0.1234/MTok')
  // When a zero-token count is passed, render "-" even if a stale non-zero price slipped through.
  assert.equal(fmtPricePerMtok(5, 0), '-')
  assert.equal(fmtPricePerMtok(5, 100), '$5.0000/MTok')
})

test('effectivePricePerMtok divides bill by MTok and returns 0 (the "-" sentinel) on zero tokens', () => {
  // $0.50 over 1,000,000 tokens = $0.50/MTok.
  assert.equal(effectivePricePerMtok(0.5, 1_000_000), 0.5)
  // $0.25 over 500,000 tokens = $0.50/MTok.
  assert.equal(effectivePricePerMtok(0.25, 500_000), 0.5)
  // Zero tokens -> 0 (never divide-by-zero -> Infinity).
  assert.equal(effectivePricePerMtok(1.0, 0), 0)
  assert.equal(effectivePricePerMtok(1.0, undefined), 0)
  // Garbage bill folds to 0 over real tokens.
  assert.equal(effectivePricePerMtok('x', 1_000_000), 0)
  // The whole pipeline: a zero-token row is rendered "-".
  assert.equal(fmtPricePerMtok(effectivePricePerMtok(1.0, 0), 0), '-')
})

test('fmtMoney dollar-signs USD and ISO-codes any other currency, defensive on garbage', () => {
  assert.equal(fmtMoney(1.37, 'USD'), '$1.37')
  assert.equal(fmtMoney(0.05, 'USD'), '$0.0500') // sub-$1 keeps 4dp
  // INR (the billing default) reads as amount + code, never falsely dollar-signed.
  assert.equal(fmtMoney(18, 'INR'), '18.00 INR')
  assert.equal(fmtMoney(0.12, 'INR'), '0.1200 INR')
  // Case + blank currency: lower/blank normalize; blank -> USD.
  assert.equal(fmtMoney(2, 'inr'), '2.00 INR')
  assert.equal(fmtMoney(2, ''), '$2.00')
  // Garbage amount folds to a clean zero, never NaN.
  assert.equal(fmtMoney(undefined, 'USD'), '$0.0000')
  assert.equal(fmtMoney('x', 'INR'), '0.0000 INR')
  // A negative (should not happen for a bill, but never-worse) keeps its sign.
  assert.equal(fmtMoney(-3, 'USD'), '$-3.00')
})

test('confidenceLabel pairs the state word with a clamped percent; empty state -> conservative "estimated"', () => {
  assert.equal(confidenceLabel('calibrated', 0.83), 'calibrated (83%)')
  assert.equal(confidenceLabel('stale', 0.5), 'stale (50%)')
  // An OLD server (no state) reads as the most conservative label, never "calibrated".
  assert.equal(confidenceLabel('', 0.9), 'estimated (90%)')
  assert.equal(confidenceLabel(undefined, undefined), 'estimated (0%)')
  // Score clamped to [0,1] so a malformed >1 never shows 130%.
  assert.equal(confidenceLabel('calibrated', 1.3), 'calibrated (100%)')
  assert.equal(confidenceLabel('calibrated', -0.5), 'calibrated (0%)')
})

test('savingsStatusLabel maps the proof taxonomy; unknown -> conservative "estimated"', () => {
  assert.equal(savingsStatusLabel('verified'), 'verified')
  assert.equal(savingsStatusLabel('sampled'), 'sampled')
  assert.equal(savingsStatusLabel('estimated'), 'estimated')
  assert.equal(savingsStatusLabel('unverified'), 'unverified')
  assert.equal(savingsStatusLabel('no_baseline'), 'no baseline')
  // Case-insensitive + unknown/empty fold to the conservative "estimated" (never over-claim).
  assert.equal(savingsStatusLabel('VERIFIED'), 'verified')
  assert.equal(savingsStatusLabel(''), 'estimated')
  assert.equal(savingsStatusLabel(undefined), 'estimated')
  assert.equal(savingsStatusLabel('weird'), 'estimated')
})

test('savingsIsClaimed is true only for verified/sampled (the confidence floor)', () => {
  assert.equal(savingsIsClaimed('verified'), true)
  assert.equal(savingsIsClaimed('sampled'), true)
  assert.equal(savingsIsClaimed('estimated'), false)
  assert.equal(savingsIsClaimed('unverified'), false)
  assert.equal(savingsIsClaimed('no_baseline'), false)
  assert.equal(savingsIsClaimed(undefined), false)
})

test('extractBilling reads every additive field with a default (OLD server -> all-zero/neutral)', () => {
  const full = extractBilling({
    bcu_total: 1200,
    bcu_fee_usd: 0.12,
    customer_bill_usd: 0.34,
    byte_supplier_cost_usd: 0.08,
    pass_through_usd: 0.2,
    premium_usd: 0.01,
    value_share_usd: 0.02,
    confidence_score: 0.77,
    confidence_state: 'calibrated',
    savings_status: 'verified',
    baseline_policy_version: 3,
    invoice_currency: 'INR',
    effective_price_per_mtok: 1.5,
  })
  assert.equal(full.bcuTotal, 1200)
  assert.equal(full.bcuFeeUsd, 0.12)
  assert.equal(full.customerBillUsd, 0.34)
  assert.equal(full.byteSupplierCostUsd, 0.08)
  assert.equal(full.passThroughUsd, 0.2)
  assert.equal(full.premiumUsd, 0.01)
  assert.equal(full.valueShareUsd, 0.02)
  assert.equal(full.confidenceScore, 0.77)
  assert.equal(full.confidenceState, 'calibrated')
  assert.equal(full.savingsStatus, 'verified')
  assert.equal(full.baselinePolicyVersion, 3)
  assert.equal(full.invoiceCurrency, 'INR')
  assert.equal(full.effectivePricePerMtok, 1.5)

  // OLD server: the object has NONE of the new keys. Every numeric is 0, every string ''.
  const old = extractBilling({ model: 'gpt-4o', tokens_in: 10, tokens_out: 5 })
  assert.equal(old.bcuTotal, 0)
  assert.equal(old.bcuFeeUsd, 0)
  assert.equal(old.customerBillUsd, 0)
  assert.equal(old.confidenceState, '')
  assert.equal(old.savingsStatus, '')
  assert.equal(old.invoiceCurrency, '')
  assert.equal(old.effectivePricePerMtok, 0)
  // undefined row -> all-zero, never throws.
  const none = extractBilling(undefined)
  assert.equal(none.bcuTotal, 0)
  assert.equal(none.savingsStatus, '')
})

test('billView reconciles the total, defaults the currency/status, and flags invoiced honestly', () => {
  const invoiced: BillPayload = {
    pass_through_usd: 1.0,
    bcu_fee_usd: 0.5,
    platform_fee_usd: 2.0,
    value_share_usd: 0.25,
    customer_bill_usd: 3.75,
    currency: 'INR',
    status: 'invoiced',
    razorpay_invoice_id: 'inv_ABC123',
    period: '2026-06',
  }
  const v = billView(invoiced)
  assert.equal(v.passThroughUsd, 1.0)
  assert.equal(v.bcuFeeUsd, 0.5)
  assert.equal(v.platformFeeUsd, 2.0)
  assert.equal(v.valueShareUsd, 0.25)
  assert.equal(v.customerBillUsd, 3.75)
  assert.equal(v.currency, 'INR')
  assert.equal(v.status, 'invoiced')
  assert.equal(v.invoiced, true)
  assert.equal(v.razorpayInvoiceId, 'inv_ABC123')
  assert.equal(v.period, '2026-06')
})

test('billView defaults to accrued + USD and sums the parts when the total is omitted', () => {
  // No status -> the honest "accrued" default; no currency -> USD; no total -> sum of the parts.
  const v = billView({ pass_through_usd: 1.0, bcu_fee_usd: 0.5, platform_fee_usd: 2.0, value_share_usd: 0.25 })
  assert.equal(v.status, 'accrued')
  assert.equal(v.invoiced, false)
  assert.equal(v.currency, 'USD')
  assert.equal(v.customerBillUsd, 3.75) // 1.0 + 0.5 + 2.0 + 0.25
  assert.equal(v.razorpayInvoiceId, '')
  // An empty/undefined payload is an all-zero accrued bill, never a throw.
  const empty = billView(undefined)
  assert.equal(empty.status, 'accrued')
  assert.equal(empty.customerBillUsd, 0)
  assert.equal(empty.currency, 'USD')
})

test('billView lower-cases the status so the invoiced flag is robust', () => {
  assert.equal(billView({ status: 'INVOICED' }).invoiced, true)
  assert.equal(billView({ status: 'Accrued' }).invoiced, false)
})

test('summaryRevenue reads the revenue block + confidence split off the summary (OLD server -> zeros)', () => {
  const rev = summaryRevenue({
    savings_usd: 12.34, // legacy key is untouched / not read into the revenue view
    revenue: {
      pass_through_usd: 10,
      platform_fee_usd: 20,
      bcu_fee_usd: 5,
      premium_usd: 1,
      value_share_usd: 2,
      customer_bill_usd: 18,
      gross_billings_usd: 38,
      net_revenue_usd: 28,
      bcu_total: 9000,
    },
    verified_savings_requests: 7,
    sampled_savings_requests: 3,
    estimated_savings_requests: 11,
    effective_price_per_mtok: 1.25,
  })
  assert.equal(rev.passThroughUsd, 10)
  assert.equal(rev.platformFeeUsd, 20)
  assert.equal(rev.bcuFeeUsd, 5)
  assert.equal(rev.premiumUsd, 1)
  assert.equal(rev.valueShareUsd, 2)
  assert.equal(rev.customerBillUsd, 18)
  assert.equal(rev.grossBillingsUsd, 38)
  assert.equal(rev.netRevenueUsd, 28)
  assert.equal(rev.bcuTotal, 9000)
  assert.equal(rev.verifiedSavingsRequests, 7)
  assert.equal(rev.sampledSavingsRequests, 3)
  assert.equal(rev.estimatedSavingsRequests, 11)
  assert.equal(rev.effectivePricePerMtok, 1.25)

  // The split + price may live INSIDE revenue on some builds; that path resolves too.
  const nested = summaryRevenue({
    revenue: { verified_savings_requests: 4, effective_price_per_mtok: 2.0, bcu_total: 100 },
  })
  assert.equal(nested.verifiedSavingsRequests, 4)
  assert.equal(nested.effectivePricePerMtok, 2.0)
  assert.equal(nested.bcuTotal, 100)

  // OLD server: no `revenue` block at all -> a zero-filled view, never a throw.
  const old = summaryRevenue({ total_requests: 5, savings_usd: 1.0 })
  assert.equal(old.customerBillUsd, 0)
  assert.equal(old.bcuTotal, 0)
  assert.equal(old.verifiedSavingsRequests, 0)
  assert.equal(old.effectivePricePerMtok, 0)
  assert.deepEqual(summaryRevenue(undefined), old)
})
