import assert from 'node:assert/strict'
import { test } from 'node:test'

import { type AttestationEnvelope, parseCanonicalJson, payloadHash, signPayloadHash, verifyEnvelope } from '../../lib/attest'
import {
  dominanceWord,
  fmtCi95,
  fmtReductionPct,
  type ProofPayload,
  proofJsonEnvelopeResult,
  proofJsonEnvelopeText,
  proofHeadlineView,
  refusalReason,
  renderTasksTable,
  signatureLine,
  verdictWord,
} from './index'

// `bytevion prove` renders + offline-verifies the PROOF the backend emits as a byte_attest
// envelope. The rendering is a set of PURE exported functions over the proof PAYLOAD, so they
// test with NO server (the command only wires the api client to feed them). The envelope below
// is byte-identical to what the reference signer (lib/attest buildEnvelope, which mirrors the
// Python backend byte-for-byte) produces for this exact payload + key, so any drift in the
// canonicalizer or the proof schema the CLI reads fails the build.
//
// HONESTY contract asserted here: quality is the verifier STATE only (held/review/unverified),
// never a number/p-value; n + the 95% CIs are always shown; a weak proof (passed=false) is
// rendered as a REFUSAL with its reason and never as a win.

// The exact per-org key the reference signer used. For the CLI this IS the raw HMAC key the
// offline verifier consumes (the org operator exports it).
const ORG_KEY = 'org-key-prove-001'

// Python/attest-reference values for the strong PASS fixture (regenerated must match EXACTLY).
const REF = {
  fingerprint: 'cc141f749fcc3696',
  passPayloadSha: 'c788f8c956f22d94a4413a98de3416d30ede26bdef81e5a7282e7acd36e3a570',
  passSignature: '8760312013c7eda94abc9f4a115d8a217432b887e5ca6a9ce145dd0c4105f82b',
  weakPayloadSha: '329c32bea51c633b5ece5552c4a1b6e577272e88c0e68bcbae5faf11c672ace7',
  weakSignature: '55645ba25702513d2f9f803e673aa7bd138a020f5dd8acaf6a904c1df0a73e8e',
}

// A strong, PASSING proof payload: 30 observations, both tasks never-worse, tight CIs. Returned
// fresh from a factory so a test that tampers with it never bleeds into another.
function passPayload(): ProofPayload {
  return {
    schema_version: 'byte.proof.v1',
    generated_at: '2026-06-08T00:00:00Z',
    suite_source: 'suite',
    n: 30,
    samples_per_task: 3,
    tasks: [
      {
        prompt_hash: 'aaaa111122223333',
        direct: { cost_usd: 0.02, latency_ms: 2400, quality_state: 'held' },
        byte: { cost_usd: 0.008, latency_ms: 1500, quality_state: 'held' },
        dominance_status: 'dominated',
      },
      {
        prompt_hash: 'bbbb444455556666',
        direct: { cost_usd: 0.03, latency_ms: 3000, quality_state: 'held' },
        byte: { cost_usd: 0.021, latency_ms: 2700, quality_state: 'review' },
        dominance_status: 'neutral',
      },
    ],
    aggregate: {
      cost_reduction_pct: 42.5,
      latency_reduction_pct: 28.0,
      never_worse_count: 29,
      dominance_pass_rate: 0.9667,
      quality_held_count: 25,
    },
    ci: {
      cost_reduction_pct_ci95: [31.2, 53.8],
      latency_reduction_pct_ci95: [19.4, 36.6],
    },
    passed: true,
    refusal_reason: '',
  }
}

// A WEAK / REFUSED proof payload: n=2, CIs that straddle zero, so the server set passed=false
// with a refusal reason. Byte-identical to the reference signer's weak envelope.
function weakPayload(): ProofPayload {
  return {
    schema_version: 'byte.proof.v1',
    generated_at: '2026-06-08T00:00:00Z',
    suite_source: 'history',
    n: 2,
    samples_per_task: 1,
    tasks: [
      {
        prompt_hash: 'cccc777788889999',
        direct: { cost_usd: 0.01, latency_ms: 1200, quality_state: 'unverified' },
        byte: { cost_usd: 0.009, latency_ms: 1100, quality_state: 'unverified' },
        dominance_status: 'neutral',
      },
    ],
    aggregate: {
      cost_reduction_pct: 10.0,
      latency_reduction_pct: 8.3,
      never_worse_count: 2,
      dominance_pass_rate: 1.0,
      quality_held_count: 0,
    },
    ci: {
      cost_reduction_pct_ci95: [-40.0, 60.0],
      latency_reduction_pct_ci95: [-35.0, 51.6],
    },
    passed: false,
    refusal_reason: 'not enough samples to claim a win (n=2 below the 8-sample floor)',
  }
}

// Wrap a payload in the signed envelope the backend emits. The hash + signature are pinned to
// the reference values so a real offline verification (not a self-signed circle) is exercised.
// The OUTER schema is the REAL per-artifact schema the backend stamps on a proof
// (byte.proof.v1), NOT the generic byte.attestation.v1 the old fixture hand-set - which masked
// BV-002 (the verifier used to reject every real proof on schema alone). The outer schema is
// metadata only (not part of the signed payload hash), so the pinned hash/signature stay valid.
function passEnvelope(): AttestationEnvelope {
  return {
    schema_version: 'byte.proof.v1',
    payload: passPayload(),
    payload_sha256: REF.passPayloadSha,
    signed_at: '2026-06-08T00:00:00Z',
    key_fingerprint: REF.fingerprint,
    signature: REF.passSignature,
  }
}

function weakEnvelope(): AttestationEnvelope {
  return {
    schema_version: 'byte.proof.v1',
    payload: weakPayload(),
    payload_sha256: REF.weakPayloadSha,
    signed_at: '2026-06-08T00:00:00Z',
    key_fingerprint: REF.fingerprint,
    signature: REF.weakSignature,
  }
}

// --- reduction-percent formatting: explicit sign, neutral zero, never NaN ---

test('fmtReductionPct signs a reduction and zeros cleanly', () => {
  assert.equal(fmtReductionPct(0), '0%')
  assert.equal(fmtReductionPct(42.5), '+42.5%')
  // a negative reduction (Byte was MORE expensive on this slice) must read as a loss, not a win
  assert.equal(fmtReductionPct(-5.2), '-5.2%')
  assert.equal(fmtReductionPct(undefined), '0%')
  assert.equal(fmtReductionPct('nope'), '0%')
})

// --- CI rendering: always a bracketed pair; a malformed CI is visibly incomplete ---

test('fmtCi95 renders a [lo, hi] percent pair and degrades a bad CI to dashes', () => {
  assert.equal(fmtCi95([31.2, 53.8]), '[31.2%, 53.8%]')
  // a CI that straddles zero is shown faithfully (it is exactly what justifies a refusal)
  assert.equal(fmtCi95([-40.0, 60.0]), '[-40.0%, 60.0%]')
  assert.equal(fmtCi95(undefined), '[-, -]')
  assert.equal(fmtCi95([1]), '[-, -]')
  assert.equal(fmtCi95(['x', 'y']), '[-, -]')
})

// --- dominance wording is honest (never-worse vs the direct baseline, no overclaim, no p-value) ---

test('dominanceWord maps ONLY the winning token to never-worse (BV-029)', () => {
  // The backend's verdict set is dominant | partial | neutral | regressed. ONLY "dominant" is the
  // never-worse win.
  assert.equal(dominanceWord('dominant'), 'never-worse')
  assert.equal(dominanceWord('neutral'), 'neutral')
  assert.equal(dominanceWord('regressed'), 'regressed')
  // BV-029: the antonym "dominated" must NOT be collapsed into the positive verdict; it passes
  // through verbatim so a losing/unknown token is never dressed up as a win.
  assert.equal(dominanceWord('dominated'), 'dominated')
  // any other token (e.g. partial, or a future value) passes through rather than being invented
  assert.equal(dominanceWord('partial'), 'partial')
  assert.equal(dominanceWord('weird'), 'weird')
  // never asserts statistical significance / p-values
  assert.ok(!/p\s*[<=]|significan|p-value/i.test(dominanceWord('dominant')))
})

// --- verdict word + refusal reason ---

test('verdictWord is proven only when passed, else refused', () => {
  assert.equal(verdictWord({ passed: true }), 'proven')
  assert.equal(verdictWord({ passed: false }), 'refused')
})

test('refusalReason is empty on a pass and verbatim (with a precise fallback) on a refusal', () => {
  assert.equal(refusalReason({ passed: true, refusal_reason: 'ignored' }), '')
  assert.equal(
    refusalReason({ passed: false, refusal_reason: 'not enough samples to claim a win (n=2 below the 8-sample floor)' }),
    'not enough samples to claim a win (n=2 below the 8-sample floor)',
  )
  // a refusal with no server-supplied reason still says WHY (the canonical default)
  assert.equal(refusalReason({ passed: false }), 'not enough samples to claim a win')
  assert.equal(refusalReason({ passed: false, refusal_reason: '   ' }), 'not enough samples to claim a win')
})

// --- the headline view: the reductions, their CIs, n + samples, the dominance/quality counts ---

test('proofHeadlineView surfaces the reductions WITH their CIs and n', () => {
  const v = proofHeadlineView(passPayload())
  assert.equal(v.n, 30)
  assert.equal(v.samplesPerTask, 3)
  assert.equal(v.suiteSource, 'suite')
  assert.equal(v.costReduction, '+42.5%')
  assert.equal(v.costReductionCi, '[31.2%, 53.8%]')
  assert.equal(v.latencyReduction, '+28.0%')
  assert.equal(v.latencyReductionCi, '[19.4%, 36.6%]')
  assert.equal(v.neverWorseCount, 29)
  // a 0..1 fraction is scaled to a percent
  assert.equal(v.dominancePassRate, '96.7%')
  assert.equal(v.qualityHeldCount, 25)
  assert.equal(v.passed, true)
})

test('proofHeadlineView on a refused proof reports passed=false (so the command can refuse)', () => {
  const v = proofHeadlineView(weakPayload())
  assert.equal(v.passed, false)
  assert.equal(v.n, 2)
  // the straddling CI is carried through faithfully
  assert.equal(v.costReductionCi, '[-40.0%, 60.0%]')
})

// --- signature head line (never the full signature) ---

test('signatureLine shows the key fingerprint + payload-hash head + schema, not the signature', () => {
  const line = signatureLine(passEnvelope())
  assert.ok(line.includes(REF.fingerprint))
  assert.ok(line.includes(REF.passPayloadSha.slice(0, 16) + '…'))
  // the real per-artifact schema (byte.proof.v1), reflecting what the backend actually stamps
  assert.ok(line.includes('byte.proof.v1'))
  // the raw signature is never printed
  assert.ok(!line.includes(REF.passSignature))
  // an unsigned/empty envelope degrades cleanly
  assert.ok(signatureLine(undefined).includes('unsigned'))
})

// --- the per-task table: direct vs byte cost/latency, the verifier STATE, the dominance word ---

test('renderTasksTable shows each task with direct-vs-byte and the verifier STATE (not a score)', () => {
  const out = renderTasksTable(passPayload())
  // both task hashes (truncated) present
  assert.ok(out.includes('aaaa111122223333'))
  assert.ok(out.includes('bbbb444455556666'))
  // direct vs byte cost both rendered
  assert.ok(out.includes('$0.0200')) // direct cost task 1
  assert.ok(out.includes('$0.0080')) // byte cost task 1
  // latency in ms for both sides
  assert.ok(out.includes('2,400ms'))
  assert.ok(out.includes('1,500ms'))
  // quality is the verifier STATE word, never a number/p-value
  assert.ok(out.includes('held'))
  assert.ok(out.includes('review'))
  assert.ok(!/p\s*[<=]\s*0?\.\d|p-value/i.test(out))
  // BV-029: the fixture's task-1 verdict is the antonym "dominated"; it must render VERBATIM
  // (never collapsed into the positive "never-worse"); task-2 "neutral" renders as "neutral".
  assert.ok(out.includes('dominated'))
  assert.ok(out.includes('neutral'))
  // and because neither task is the winning "dominant" token, "never-worse" must NOT appear.
  assert.ok(!out.includes('never-worse'))
})

test('renderTasksTable renders an empty proof without throwing (never-worse degrade)', () => {
  const empty: ProofPayload = { ...passPayload(), tasks: [] }
  assert.doesNotThrow(() => renderTasksTable(empty))
})

// --- OFFLINE verification: a signed fixture verifies; a tampered one fails (CI-gateable) ---

test('a signed proof fixture verifies OFFLINE with the per-org key (byte-compatible with the signer)', () => {
  const result = verifyEnvelope(passEnvelope(), ORG_KEY)
  assert.equal(result.ok, true)
  assert.equal(result.reason, '')
})

test('the weak/refused proof is still a VALID signed envelope (a refusal is signed too)', () => {
  // A refusal must be tamper-evident exactly like a pass: the server signs it, so verify passes
  // and the command relies on payload.passed (not the signature) to decide refuse-vs-win.
  const result = verifyEnvelope(weakEnvelope(), ORG_KEY)
  assert.equal(result.ok, true)
  // and the payload it carries is honestly a refusal
  const payload = weakEnvelope().payload as ProofPayload
  assert.equal(payload.passed, false)
  assert.equal(verdictWord(payload), 'refused')
  assert.ok(refusalReason(payload).length > 0)
})

test('proofJsonEnvelopeResult returns a refused signed envelope while setting a nonzero exit code', () => {
  const previous = process.exitCode
  try {
    process.exitCode = 0
    const envelope = weakEnvelope()
    assert.equal(proofJsonEnvelopeResult(envelope), envelope)
    assert.equal(process.exitCode, 1)
  } finally {
    process.exitCode = previous
  }
})

test('a tampered proof payload fails verification (payload hash mismatch)', () => {
  const env = passEnvelope()
  // Inflate the headline cost reduction but keep the signed hash/signature: the recomputed hash
  // no longer matches, so a doctored win is caught.
  ;(env.payload as ProofPayload).aggregate.cost_reduction_pct = 99.9
  const result = verifyEnvelope(env, ORG_KEY)
  assert.equal(result.ok, false)
  assert.equal(result.reason, 'payload_hash_mismatch')
})

test('a tampered signature fails (seal broken, payload intact)', () => {
  const env = passEnvelope()
  const sig = env.signature
  env.signature = sig.slice(0, -1) + (sig.endsWith('0') ? '1' : '0')
  const result = verifyEnvelope(env, ORG_KEY)
  assert.equal(result.ok, false)
  assert.equal(result.reason, 'signature_mismatch')
})

test('the wrong key is reported as a key-fingerprint mismatch', () => {
  const result = verifyEnvelope(passEnvelope(), 'a-different-org-key')
  assert.equal(result.ok, false)
  assert.equal(result.reason, 'key_fingerprint_mismatch')
})

// --- cross-impl byte parity: the pinned hash/signature are reproducible from the payload+key ---

test('the pinned proof hash + signature are reproducible from the payload and key', () => {
  // This is the byte-compatibility contract the whole offline proof rests on: recomputing the
  // payload hash and the HMAC signature from the fixture payload + key reproduces the reference
  // values the backend signer emitted. Any drift in the JS canonicalizer fails here.
  assert.equal(payloadHash(passPayload()), REF.passPayloadSha)
  assert.equal(signPayloadHash(REF.passPayloadSha, ORG_KEY), REF.passSignature)
  assert.equal(payloadHash(weakPayload()), REF.weakPayloadSha)
  assert.equal(signPayloadHash(REF.weakPayloadSha, ORG_KEY), REF.weakSignature)
})

// --- BV-001 / BV-002 / BV-034 RESIDUAL: a FRESHLY EXPORTED proof with SUB-$0.0001 per-task
// costs and the REAL byte.proof.v1 outer schema must round-trip `prove --out` -> `prove verify`.
// The old fixtures masked the bugs on every axis: clean >=$0.0001 costs, the generic
// byte.attestation.v1 outer schema, and JS-literal payloads that never hit the float-preserving
// parse. This is the EXACT JSON TEXT `prove --out` writes (canonical Python json.dumps form:
// 9e-05 / 1.54e-06 / 5e-05 micro costs, an integral-float 0.0 byte cost, a 1.0 pass-rate), parsed
// the way `prove verify` parses the file. The hash/signature are the byte-for-byte
// Python-reference values for this exact envelope. ---

const FRESH_PROVE_KEY = 'org-key-prove-fresh-002'

const FRESH_PROOF_TEXT = `{
  "schema_version": "byte.proof.v1",
  "payload": {
    "schema_version": "byte.proof.v1",
    "generated_at": "2026-06-08T00:00:00Z",
    "suite_source": "suite",
    "n": 12,
    "samples_per_task": 3,
    "tasks": [
      {
        "prompt_hash": "fresh111122223333",
        "direct": { "cost_usd": 9e-05, "latency_ms": 2400, "quality_state": "held" },
        "byte": { "cost_usd": 1.54e-06, "latency_ms": 1500, "quality_state": "held" },
        "dominance_status": "dominated"
      },
      {
        "prompt_hash": "fresh444455556666",
        "direct": { "cost_usd": 5e-05, "latency_ms": 3000, "quality_state": "held" },
        "byte": { "cost_usd": 0.0, "latency_ms": 2700, "quality_state": "review" },
        "dominance_status": "neutral"
      }
    ],
    "aggregate": { "cost_reduction_pct": 62.5, "latency_reduction_pct": 28.0, "never_worse_count": 12, "dominance_pass_rate": 1.0, "quality_held_count": 9 },
    "ci": { "cost_reduction_pct_ci95": [51.2, 73.8], "latency_reduction_pct_ci95": [19.4, 36.6] },
    "passed": true,
    "refusal_reason": ""
  },
  "payload_sha256": "6c3b97a97c7b366a7025b04ce9fb690e7daf3d91b55cbcbada8380f6325b2b90",
  "signed_at": "2026-06-08T00:00:00Z",
  "key_fingerprint": "bdc032b7dcad7b1d",
  "signature": "c60cc631fc23ff16dec9cf2a25adc959f4010de98518f0b15a96971ee1e3d691"
}`

test('a FRESH sub-$0.0001 proof export with the REAL byte.proof.v1 schema round-trips through verify (BV-001/002/034)', () => {
  // Parse the file the way `prove verify` does (float-preserving), then verify against the org
  // key. This FAILED before on two counts: the verifier rejected byte.proof.v1 on schema alone
  // (BV-002), and even after that the micro-cost hashes diverged (1.54e-06 -> 0.00000154, BV-034).
  const env = parseCanonicalJson(FRESH_PROOF_TEXT) as AttestationEnvelope
  assert.equal(env.schema_version, 'byte.proof.v1')
  const result = verifyEnvelope(env, FRESH_PROVE_KEY)
  assert.equal(result.ok, true)
  assert.equal(result.reason, '')
})

test('the fresh proof is honestly a PASS and tampering a sub-$0.0001 cost still fails verification (BV-001/034)', () => {
  const env = parseCanonicalJson(FRESH_PROOF_TEXT) as AttestationEnvelope
  const payload = env.payload as ProofPayload
  assert.equal(payload.passed, true)
  assert.equal(verdictWord(payload), 'proven')
  // Inflate a sub-$0.0001 byte cost after signing; the recomputed payload hash no longer matches,
  // so a doctored micro-cost is caught (the verifier is a real check, not a rubber stamp).
  ;(env.payload as any).tasks[0].byte.cost_usd = 9.99e-7
  const result = verifyEnvelope(env, FRESH_PROVE_KEY)
  assert.equal(result.ok, false)
  assert.equal(result.reason, 'payload_hash_mismatch')
})

test('proofJsonEnvelopeText preserves raw proof JSON so redirected --json remains verifiable', () => {
  const parsed = JSON.parse(FRESH_PROOF_TEXT) as AttestationEnvelope
  const previous = process.exitCode
  try {
    process.exitCode = 0
    const emitted = proofJsonEnvelopeText(parsed, FRESH_PROOF_TEXT)
    assert.equal(emitted, FRESH_PROOF_TEXT.trim())
    const env = parseCanonicalJson(emitted) as AttestationEnvelope
    const result = verifyEnvelope(env, FRESH_PROVE_KEY)
    assert.equal(result.ok, true)
    assert.equal(result.reason, '')

    const reserialized = JSON.stringify(parsed)
    const broken = verifyEnvelope(parseCanonicalJson(reserialized) as AttestationEnvelope, FRESH_PROVE_KEY)
    assert.equal(broken.ok, false)
    assert.equal(broken.reason, 'payload_hash_mismatch')
    assert.equal(process.exitCode, 0)
  } finally {
    process.exitCode = previous
  }
})

test('proofJsonEnvelopeText still marks a refused proof nonzero', () => {
  const envelope = weakEnvelope()
  const previous = process.exitCode
  try {
    process.exitCode = 0
    const emitted = proofJsonEnvelopeText(envelope, JSON.stringify(envelope))
    assert.equal(JSON.parse(emitted).payload.passed, false)
    assert.equal(process.exitCode, 1)
  } finally {
    process.exitCode = previous
  }
})
