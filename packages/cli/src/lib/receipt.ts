import { createHash } from 'node:crypto'

import { canonicalJson, type AttestationEnvelope, verifyEnvelope } from './attest'

// Byte Receipts (F-receipts). An append-only, per-org hash chain over the real economic
// record (raw / byte / savings split + dominance status + the price-snapshot id), sealed
// by a single signed checkpoint envelope. A skeptic verifies the whole thing OFFLINE with
// no server: recompute every link's hash, confirm the chain is unbroken, then verify the
// checkpoint signature with the per-org key (the K1 attestation core in ./attest).
//
// The BACKEND emits this exact shape and the CLI here only verifies it, so the chain hash
// and the checkpoint signature MUST be computed byte-for-byte the way the backend does:
//   entry_hash = sha256-hex( prev_hash + canonical_json(entry fields EXCLUDING entry_hash) )
//   canonical_json == ./attest canonicalJson == python json.dumps(sort_keys, no-space).
//
// CAVEAT (stated in-product): this proves INTEGRITY + internal consistency of Byte's own
// records (nothing was altered or reordered after the fact), NOT provider-countersigned
// ground truth of the underlying costs.

// One ledger entry. The fields are the economic record the backend chains; `entry_hash`
// is the chain link and is the ONLY field excluded from its own preimage. Every other
// field (including `prev_hash` and `seq`) is part of the canonical-JSON body that the
// hash commits to, so reordering, deleting, or editing any of them breaks the chain.
export interface ReceiptEntry {
  seq: number
  request_id: string
  prev_hash: string
  entry_hash: string
  raw_cost_usd: number
  byte_cost_usd: number
  savings_usd: number
  dominance_status: string
  price_snapshot_id: string
  usage_source: string
  created_at: string
}

// The signed checkpoint payload: a summary the checkpoint envelope attests. `head_hash`
// pins the chain tip, so signing the checkpoint signs the entire chain transitively (the
// tip's hash depends on every prior link). The totals + window let a reader trust the
// headline numbers without re-summing, but verify() recomputes them anyway.
export interface ReceiptCheckpointPayload {
  head_hash: string
  count: number
  window_start: string
  window_end: string
  total_raw_usd: number
  total_byte_usd: number
  total_savings_usd: number
  regressed_count: number
}

// The full receipt document the backend emits and `receipt verify` consumes.
export interface Receipt {
  schema_version: string
  org_fingerprint: string
  // A standard K1 attestation envelope whose payload is a ReceiptCheckpointPayload.
  checkpoint: AttestationEnvelope
  entries: ReceiptEntry[]
}

// The genesis predecessor for seq 0. The first entry chains onto 64 zero hex chars (a
// sha256-width sentinel) so "no previous link" is itself a fixed, verifiable value rather
// than an empty string a forger could special-case.
export const GENESIS_PREV_HASH = '0'.repeat(64)

// sha256-hex of a UTF-8 string. Local copy (attest keeps its own private) so the receipt
// chain math is self-contained and obviously identical to the backend's hashlib.sha256.
function sha256Hex(text: string): string {
  return createHash('sha256').update(text, 'utf8').digest('hex')
}

// Recompute one entry's chain hash exactly as the backend does:
//   sha256-hex( prev_hash + canonical_json(entry WITHOUT entry_hash) )
// The body is the entry's own canonical JSON with the `entry_hash` key removed (it cannot
// commit to itself); `prev_hash` stays IN the body AND is prepended, mirroring the backend
// contract verbatim so the two sides agree to the byte. Exported for the cross-impl test.
export function computeEntryHash(entry: ReceiptEntry): string {
  const body: Record<string, unknown> = { ...entry }
  delete body.entry_hash
  return sha256Hex(String(entry.prev_hash ?? '') + canonicalJson(body))
}

// Outcome of verifying a receipt end to end. `ok` gates the process exit code; the rest is
// the human/JSON report. `brokenAt` pinpoints the seq of the FIRST link that failed (chain
// edit or a checkpoint failure carries its own reason), so the operator knows exactly where.
export interface ReceiptVerifyResult {
  ok: boolean
  // Stable machine reason, '' on success: 'chain_broken' | 'checkpoint_<envelope reason>' |
  // 'empty' | 'head_hash_mismatch' | 'malformed'.
  reason: string
  // Seq of the first broken chain link, or undefined when the break is not a chain link
  // (e.g. a checkpoint signature failure on an otherwise-intact chain).
  brokenAt?: number
  // Recomputed totals over the verified chain (authoritative for the printed summary).
  count: number
  totalRawUsd: number
  totalByteUsd: number
  totalSavingsUsd: number
  regressedCount: number
  // The chain tip we recomputed (the last entry's entry_hash, or genesis for an empty chain).
  headHash: string
}

// Coerce a JSON-ish numeric to a finite number, else 0. The economic fields arrive as JSON
// numbers; a missing/garbage value folds to 0 so a malformed entry still hashes and sums
// deterministically rather than poisoning the totals with NaN.
function num(v: unknown): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : Number(v) || 0
}

// A dominance status counts as a regression when it is exactly 'regressed' (the never-worse
// oracle's negative verdict). Anything else (dominated / neutral / unknown) is not counted.
function isRegressed(status: unknown): boolean {
  return String(status ?? '').toLowerCase() === 'regressed'
}

// Verify a receipt OFFLINE against a candidate per-org key. Two independent checks, both
// of which must pass:
//   1) The hash chain is unbroken: entry[0].prev_hash == genesis, every entry_hash equals
//      its recomputed value, and each entry's prev_hash equals the previous entry_hash.
//      The FIRST failure short-circuits with its seq (a forger who edits link K cannot make
//      links > K verify, so reporting the earliest break is the honest, precise signal).
//   2) The checkpoint envelope verifies under `orgKey` (signature + payload hash via the K1
//      verifier) AND its head_hash equals the chain tip we recomputed, so the signature is
//      bound to THIS chain and not a different one with the same totals.
// Never throws on malformed input: a non-object / non-array-entries receipt returns a
// failure result, so a CI gate gets a clean nonzero rather than a stack trace.
export function verifyReceipt(receipt: unknown, orgKey: string): ReceiptVerifyResult {
  const empty: ReceiptVerifyResult = {
    ok: false,
    reason: 'malformed',
    count: 0,
    totalRawUsd: 0,
    totalByteUsd: 0,
    totalSavingsUsd: 0,
    regressedCount: 0,
    headHash: GENESIS_PREV_HASH,
  }
  if (!receipt || typeof receipt !== 'object') return empty
  const doc = receipt as Partial<Receipt>
  const entries = doc.entries
  if (!Array.isArray(entries)) return empty

  // --- 1) walk the chain link by link ---
  let prev = GENESIS_PREV_HASH
  let totalRawUsd = 0
  let totalByteUsd = 0
  let totalSavingsUsd = 0
  let regressedCount = 0
  for (let i = 0; i < entries.length; i++) {
    const entry = entries[i] as ReceiptEntry
    const seq = typeof entry?.seq === 'number' ? entry.seq : i
    // The recorded prev_hash must equal the running tip. A reorder or a deletion shows up
    // here as the first mismatched link.
    if (String(entry?.prev_hash ?? '') !== prev) {
      return { ...empty, reason: 'chain_broken', brokenAt: seq }
    }
    // The recomputed link hash must equal the stored one. Any edit to a committed field
    // (cost, status, request id, ...) changes this and is caught at this seq.
    const expected = computeEntryHash(entry)
    if (expected !== String(entry?.entry_hash ?? '')) {
      return { ...empty, reason: 'chain_broken', brokenAt: seq }
    }
    totalRawUsd += num(entry.raw_cost_usd)
    totalByteUsd += num(entry.byte_cost_usd)
    totalSavingsUsd += num(entry.savings_usd)
    if (isRegressed(entry.dominance_status)) regressedCount++
    prev = String(entry.entry_hash)
  }
  const headHash = prev

  const base: ReceiptVerifyResult = {
    ok: false,
    reason: '',
    count: entries.length,
    totalRawUsd,
    totalByteUsd,
    totalSavingsUsd,
    regressedCount,
    headHash,
  }

  // --- 2) verify the signed checkpoint and bind it to this chain ---
  const checkpoint = doc.checkpoint
  const envResult = verifyEnvelope(checkpoint, orgKey)
  if (!envResult.ok) {
    // The chain itself is intact; the seal is not. No brokenAt (it is not a link failure).
    return { ...base, reason: `checkpoint_${envResult.reason}` }
  }
  // The (now-verified) checkpoint must pin OUR recomputed tip, else the signature attests a
  // different chain. A genuine, untampered receipt's head_hash always equals the tip.
  const payload = (checkpoint?.payload ?? {}) as Partial<ReceiptCheckpointPayload>
  if (String(payload.head_hash ?? '') !== headHash) {
    return { ...base, reason: 'head_hash_mismatch' }
  }

  return { ...base, ok: true }
}
