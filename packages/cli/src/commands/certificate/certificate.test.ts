import assert from 'node:assert/strict'
import { test } from 'node:test'

import {
  type CertificatePayload,
  certificateView,
  fmtCi95,
  fmtExcluded,
  fmtQualityFloor,
  signatureLine,
} from './index'

// `bytevion certificate` renders the savings-certificate payload the BACKEND signs. The renderers
// are PURE functions over the payload, so they test with NO server. The honesty contract asserted
// here: the 95% CI is ALWAYS shown (a malformed bound is a visible dash, never a confident 0.0%);
// the quality floor is a number-as-percent or a verbatim state word; the excluded-traffic share is
// shown honestly; a sparse / OLD-server payload degrades to dashes, never NaN.

test('fmtCi95 renders [lo%, hi%] and dashes a malformed bound', () => {
  assert.equal(fmtCi95([41.2, 58.4]), '[41.2%, 58.4%]')
  assert.equal(fmtCi95([0, 0]), '[0.0%, 0.0%]')
  // A missing / short / garbage CI is visibly incomplete, never a false "[0.0%, 0.0%]".
  assert.equal(fmtCi95(undefined), '[-, -]')
  assert.equal(fmtCi95([1]), '[-, -]')
  assert.equal(fmtCi95('nope'), '[-, -]')
  assert.equal(fmtCi95([Number.NaN, 5]), '[-, 5.0%]')
  assert.equal(fmtCi95(['x', 'y']), '[-, -]')
})

test('fmtQualityFloor: a fraction scales to a percent, a percent passes through, a word stays verbatim', () => {
  assert.equal(fmtQualityFloor(0.95), '95.0%')
  assert.equal(fmtQualityFloor(95), '95.0%') // already a percent
  assert.equal(fmtQualityFloor('held'), 'held') // a verifier state word, untouched
  assert.equal(fmtQualityFloor('0.9'), '90.0%') // numeric string -> percent
  assert.equal(fmtQualityFloor(undefined), '-')
  assert.equal(fmtQualityFloor(null), '-')
  assert.equal(fmtQualityFloor(''), '-')
  assert.equal(fmtQualityFloor(Number.NaN), '-')
})

test('fmtExcluded scales a fraction, passes a percent, and dashes a missing value', () => {
  assert.equal(fmtExcluded(0.12), '12.0%')
  assert.equal(fmtExcluded(12), '12.0%')
  assert.equal(fmtExcluded(0), '0.0%') // a real zero is shown, not dashed
  assert.equal(fmtExcluded(undefined), '-')
  assert.equal(fmtExcluded(null), '-')
  assert.equal(fmtExcluded('garbage'), '-')
})

test('signatureLine binds the envelope head and never prints a full signature', () => {
  assert.equal(
    signatureLine({ schema_version: 'byte_cert_v1', payload_sha256: 'abcdef0123456789aabbccddeeff', key_fingerprint: 'kf_99' }),
    'key kf_99 · payload abcdef0123456789… · byte_cert_v1',
  )
  // A missing envelope reads as unsigned with dashes, never a throw.
  assert.equal(signatureLine(undefined), 'key unsigned · payload - · -')
  assert.equal(signatureLine({}), 'key unsigned · payload - · -')
})

test('certificateView normalizes the whole payload for rendering', () => {
  const payload: CertificatePayload = {
    period: '2026-06',
    sample_size: 412.6,
    savings_ci95: [44.1, 55.9],
    quality_floor: 0.9,
    excluded_traffic: 0.08,
    signed_envelope: { schema_version: 'byte_cert_v1', payload_sha256: '0011223344556677', key_fingerprint: 'kf_a' },
  }
  const v = certificateView(payload)
  assert.equal(v.period, '2026-06')
  assert.equal(v.sampleSize, 413) // rounded
  assert.equal(v.savingsCi, '[44.1%, 55.9%]')
  assert.equal(v.qualityFloor, '90.0%')
  assert.equal(v.excludedTraffic, '8.0%')
  assert.equal(v.signature, 'key kf_a · payload 0011223344556677… · byte_cert_v1')
})

test('certificateView on a sparse / OLD-server payload degrades to dashes + zero, never NaN', () => {
  const v = certificateView(undefined)
  assert.equal(v.period, '-')
  assert.equal(v.sampleSize, 0)
  assert.equal(v.savingsCi, '[-, -]')
  assert.equal(v.qualityFloor, '-')
  assert.equal(v.excludedTraffic, '-')
  assert.equal(v.signature, 'key unsigned · payload - · -')
  // An empty object resolves identically.
  assert.deepEqual(certificateView({}), v)
})
