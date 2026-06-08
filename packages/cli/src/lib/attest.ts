import { createHash, createHmac, timingSafeEqual } from 'node:crypto'

// Byte Attestation envelope (K1). The keystone shared core for the F IP family
// (receipts / proof / portable policy): a payload, its content hash, a signed-at
// timestamp, a per-org key fingerprint, and a signature - verifiable OFFLINE by a
// skeptic with no server, given only the per-org key (HMAC v1).
//
// The CLI verifier here MUST mirror the backend signer byte-for-byte. The one place
// that can drift is the canonical JSON encoding, so canonicalJson() is written to
// reproduce Python's
//   json.dumps(payload, sort_keys=True, separators=(",",":"))   (ensure_ascii=True)
// exactly: keys sorted by code point, no whitespace, and every non-ASCII / control
// code unit emitted as a \uXXXX escape (surrogate pairs for astral characters).

export interface AttestationEnvelope {
  // Lets a verifier reject envelopes it does not understand and lets the algorithm
  // evolve (HMAC v1 -> Ed25519 v2) without breaking older readers.
  schema_version: string
  // The signed object. Anything JSON-serializable the backend chose to attest.
  payload: unknown
  // sha256-hex of canonicalJson(payload). The signature covers THIS string, so the
  // hash is the single bound artifact and a verifier recomputes it from the payload.
  payload_sha256: string
  // ISO-8601 instant the envelope was signed. Passed in by the signer; never derived
  // from a local clock here (verification is time-independent).
  signed_at: string
  // First 16 hex chars of sha256(per-org key). Identifies WHICH key signed without
  // revealing it, so a holder can pick the right key before verifying.
  key_fingerprint: string
  // The signature. v1 = HMAC-SHA256 hex over payload_sha256 using the per-org key.
  signature: string
}

export interface VerifyResult {
  ok: boolean
  // A stable, machine-greppable reason on failure (empty when ok). Never leaks the key.
  reason: string
}

// The signature schemes this verifier understands. v1 (hmac-sha256) ships today; the
// envelope's `signature` is keyed off schema_version so an Ed25519 v2 can be added by
// extending SIGNERS without touching callers.
export type AttestationAlgo = 'hmac-sha256'

export const ATTESTATION_SCHEMA_V1 = 'byte.attestation.v1'

// --- canonical JSON (Python json.dumps(sort_keys=True, separators=(",",":")) parity) ---

// Escape one JS string to the exact bytes Python's json encoder produces with the
// default ensure_ascii=True: short escapes for the standard set, \u00XX for other C0
// control chars, and \uXXXX for every code unit >= 0x7f (DEL and all non-ASCII). We
// iterate UTF-16 code units, so an astral character is already split into a surrogate
// pair and each half is escaped - matching Python's 😀 form byte-for-byte.
function encodeString(value: string): string {
  let out = '"'
  for (let i = 0; i < value.length; i++) {
    const code = value.charCodeAt(i)
    switch (code) {
      case 0x22:
        out += '\\"'
        break
      case 0x5c:
        out += '\\\\'
        break
      case 0x08:
        out += '\\b'
        break
      case 0x09:
        out += '\\t'
        break
      case 0x0a:
        out += '\\n'
        break
      case 0x0c:
        out += '\\f'
        break
      case 0x0d:
        out += '\\r'
        break
      default:
        if (code < 0x20 || code >= 0x7f) {
          out += '\\u' + code.toString(16).padStart(4, '0')
        } else {
          out += value[i]
        }
    }
  }
  return out + '"'
}

// Format a finite JS number the way the Python encoder would for the values that
// actually occur in attestation payloads (integers and ordinary decimals). JSON has
// no int/float distinction, so a value that arrived as 1.0 over the wire is the JS
// number 1 and serializes as "1" on both sides once it has round-tripped through JSON;
// the encoders agree on integers, -0 (both "0" after a JSON round-trip), and finite
// decimals like 1.5 / 0.1. A non-finite number is not valid JSON and is rejected by
// the caller before it reaches here.
function encodeNumber(value: number): string {
  // Number.prototype.toString already yields JSON-compatible forms (e.g. "1", "1.5",
  // "0.1", "1e+21") that match Python's float/int repr for these cases.
  return String(value)
}

// Produce the canonical JSON encoding of `obj`: recursively sorted object keys, no
// whitespace, ensure_ascii string escaping. Designed to equal, byte-for-byte, Python's
//   json.dumps(obj, sort_keys=True, separators=(",",":"))
// for the JSON value space these envelopes use (objects, arrays, strings, booleans,
// null, integers, and finite decimals). Throws on values JSON cannot represent
// (undefined, functions, NaN/Infinity, BigInt) so a malformed payload fails loudly at
// sign/verify time rather than silently producing a non-matching hash.
export function canonicalJson(obj: unknown): string {
  if (obj === null) return 'null'
  const t = typeof obj
  if (t === 'string') return encodeString(obj as string)
  if (t === 'boolean') return (obj as boolean) ? 'true' : 'false'
  if (t === 'number') {
    const n = obj as number
    if (!Number.isFinite(n)) {
      throw new Error('canonicalJson: non-finite number is not valid JSON')
    }
    return encodeNumber(n)
  }
  if (t === 'bigint') {
    // Python json.dumps emits bigints as bare integers, but JSON.parse never yields a
    // BigInt, so an attestation payload should not contain one. Reject rather than guess.
    throw new Error('canonicalJson: bigint is not supported')
  }
  if (Array.isArray(obj)) {
    // Python encodes `undefined`-equivalents inside arrays as null only via explicit
    // None; a JS hole/undefined element has no JSON form, so encode it as null to match
    // JSON.stringify's array behavior (Python arrays never contain undefined).
    const items = obj.map((item) => (item === undefined ? 'null' : canonicalJson(item)))
    return '[' + items.join(',') + ']'
  }
  if (t === 'object') {
    const record = obj as Record<string, unknown>
    // Sort keys by code point. JS's default Array.sort on strings already compares by
    // UTF-16 code unit, which matches Python's per-character ordering for the ASCII /
    // BMP keys these payloads use.
    const keys = Object.keys(record).sort()
    const parts: string[] = []
    for (const key of keys) {
      const v = record[key]
      // Python's encoder omits nothing by key, but a JS value of `undefined` has no
      // JSON representation; json.dumps would never have produced such a key, so we
      // skip it (mirroring JSON.stringify, which drops undefined-valued keys).
      if (v === undefined) continue
      parts.push(encodeString(key) + ':' + canonicalJson(v))
    }
    return '{' + parts.join(',') + '}'
  }
  // undefined / function / symbol have no JSON form.
  throw new Error(`canonicalJson: unsupported value of type ${t}`)
}

// --- hashing + signing primitives (node:crypto) ---

// sha256-hex of a UTF-8 string.
function sha256Hex(text: string): string {
  return createHash('sha256').update(text, 'utf8').digest('hex')
}

// payload_sha256 = sha256-hex of the canonical JSON of the payload.
export function payloadHash(payload: unknown): string {
  return sha256Hex(canonicalJson(payload))
}

// key_fingerprint = first 16 hex chars of sha256(per-org key).
export function keyFingerprint(orgKey: string): string {
  return sha256Hex(orgKey).slice(0, 16)
}

// v1 signature = HMAC-SHA256 hex over the payload_sha256 string using the per-org key.
export function signPayloadHash(payloadSha256: string, orgKey: string): string {
  return createHmac('sha256', orgKey).update(payloadSha256, 'utf8').digest('hex')
}

// Constant-time comparison of two hex strings. Returns false (not a length leak) when
// the lengths differ, since timingSafeEqual requires equal-length buffers.
function constantTimeEqualHex(a: string, b: string): boolean {
  const bufA = Buffer.from(a, 'utf8')
  const bufB = Buffer.from(b, 'utf8')
  if (bufA.length !== bufB.length) return false
  return timingSafeEqual(bufA, bufB)
}

// --- envelope construction + verification ---

// Build a complete v1 envelope for `payload`, signed with the per-org key. `signedAt`
// is always supplied by the caller (never now() here) so signing stays deterministic
// and testable; the backend passes the request's recorded instant.
export function buildEnvelope(payload: unknown, orgKey: string, signedAt: string): AttestationEnvelope {
  const payload_sha256 = payloadHash(payload)
  return {
    schema_version: ATTESTATION_SCHEMA_V1,
    payload,
    payload_sha256,
    signed_at: signedAt,
    key_fingerprint: keyFingerprint(orgKey),
    signature: signPayloadHash(payload_sha256, orgKey),
  }
}

// Offline verification of an envelope against a candidate per-org key. Mirrors the
// backend EXACTLY: recompute payload_sha256 from the payload, confirm it equals the
// stored hash (so a tampered payload fails), recompute the signature over that hash,
// and constant-time compare. Also checks the key_fingerprint matches the supplied key
// so a wrong key is reported as such rather than as a generic signature mismatch.
//
// Returns { ok, reason } and never throws on a malformed envelope - a payload that
// cannot be canonicalized is reported as a verification failure, not an exception.
export function verifyEnvelope(envelope: unknown, orgKey: string): VerifyResult {
  if (!envelope || typeof envelope !== 'object') {
    return { ok: false, reason: 'envelope_not_an_object' }
  }
  const env = envelope as Partial<AttestationEnvelope>
  if (typeof env.schema_version !== 'string' || !env.schema_version) {
    return { ok: false, reason: 'missing_schema_version' }
  }
  // v1 is the only scheme today. An unknown schema is refused rather than verified
  // under the wrong algorithm (a future Ed25519 verifier slots in here by version).
  if (env.schema_version !== ATTESTATION_SCHEMA_V1) {
    return { ok: false, reason: `unsupported_schema_version:${env.schema_version}` }
  }
  if (typeof env.payload_sha256 !== 'string' || !env.payload_sha256) {
    return { ok: false, reason: 'missing_payload_sha256' }
  }
  if (typeof env.signature !== 'string' || !env.signature) {
    return { ok: false, reason: 'missing_signature' }
  }
  if (!('payload' in env)) {
    return { ok: false, reason: 'missing_payload' }
  }
  if (!orgKey) {
    return { ok: false, reason: 'missing_key' }
  }

  // The supplied key must be the one named by the envelope (when a fingerprint is
  // present). This turns "you used the wrong key" into a precise reason.
  if (typeof env.key_fingerprint === 'string' && env.key_fingerprint) {
    if (!constantTimeEqualHex(keyFingerprint(orgKey), env.key_fingerprint)) {
      return { ok: false, reason: 'key_fingerprint_mismatch' }
    }
  }

  // 1) Recompute the content hash from the payload. A tampered payload no longer hashes
  //    to the stored value, so this catches payload edits before any signature math.
  let recomputedHash: string
  try {
    recomputedHash = payloadHash(env.payload)
  } catch {
    return { ok: false, reason: 'payload_not_canonicalizable' }
  }
  if (!constantTimeEqualHex(recomputedHash, env.payload_sha256)) {
    return { ok: false, reason: 'payload_hash_mismatch' }
  }

  // 2) Recompute the signature over the (now-verified) hash and constant-time compare.
  const expectedSig = signPayloadHash(env.payload_sha256, orgKey)
  if (!constantTimeEqualHex(expectedSig, env.signature)) {
    return { ok: false, reason: 'signature_mismatch' }
  }

  return { ok: true, reason: '' }
}
