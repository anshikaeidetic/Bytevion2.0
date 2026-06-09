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
// exactly: keys sorted by code point, no whitespace, every non-ASCII / control code
// unit emitted as a \uXXXX escape (surrogate pairs for astral characters), AND every
// number emitted with the SAME text CPython's float/int repr produces (the subtle
// part: Python uses scientific notation for 0 < |x| < 1e-4 or |x| >= 1e16 with a
// sign-present, >=2-digit exponent, while JS String(n) uses different thresholds and
// a 1-digit exponent - a divergence that made sub-$0.0001 micro-cost receipts fail to
// verify, see encodeNumber / pythonFloatRepr).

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

// The generic attestation schema (the default `buildEnvelope` stamp, and what an explain
// forensic carries). Per-artifact envelopes the backend signs carry their OWN outer
// schema (a proof, a receipt checkpoint, a workload plan, a run-diff, a savings
// certificate, a plan), all under the SAME HMAC-v1 algorithm, so the verifier accepts the
// whole family rather than only the generic name (a freshly exported proof/receipt is
// signed under its per-artifact schema, not byte.attestation.v1).
export const ATTESTATION_SCHEMA_V1 = 'byte.attestation.v1'

// Every outer envelope schema the backend `byte_attest.sign_for_org` stamps today. All use
// HMAC-SHA256 v1 over the canonical-JSON payload hash, so verification is identical; only the
// human label differs. A verifier that hard-coded `byte.attestation.v1` rejected every real
// artifact (BV-002), so the allow-list is the full set. Add a new schema here when the backend
// signs a new artifact; an envelope outside the set is refused (never verified blindly).
export const SUPPORTED_ATTESTATION_SCHEMAS: ReadonlySet<string> = new Set<string>([
  ATTESTATION_SCHEMA_V1,
  'byte.proof.v1',
  'byte.receipt.checkpoint.v1',
  'byte.workload_plan.v1',
  'byte.run_diff.v1',
  'byte.savings.certificate.v1',
  'byte.plan.v1',
])

// --- canonical JSON (Python json.dumps(sort_keys=True, separators=(",",":")) parity) ---

// A JSON number that arrived over the wire (or from a parsed file) as a FLOAT - i.e. its
// source lexeme contained a '.' or an exponent, so Python held it as a `float` and serializes
// it with `float.__repr__` (always a decimal point or exponent: 0.0, 1.0, 1.5, 1e-06). JS
// erases the int/float distinction on JSON.parse (0.0 and 0 both become the number 0), so the
// float-preserving parser below wraps float-lexeme numbers in this marker and canonicalJson
// honors it, reproducing Python byte-for-byte. A bare JS number with no marker is treated as an
// integer when it is integral (Python `int` -> "0", "3") and as a float otherwise (it can only
// have come from a non-integral lexeme).
export class JsonFloat {
  constructor(public readonly value: number) {}
}

// Format a non-negative finite double as CPython's `repr(float)` would (which is exactly what
// json.dumps emits for a float). CPython uses David Gay's shortest-round-trip algorithm and the
// 'r' presentation: fixed-point when the decimal exponent of the leading digit is in [-4, 15],
// otherwise scientific `d[.ddd]e(+/-)EE` with a sign and a >=2-digit zero-padded exponent. JS's
// Number.prototype.toExponential gives us the same shortest significant digits, so we recover
// the shortest mantissa + decimal exponent and lay it out under Python's rules.
function pythonFloatReprNonNeg(x: number): string {
  // Recover the shortest significant-digit string that round-trips to x, plus the base-10
  // exponent of its leading digit. Increasing precision until Number(s) === x yields exactly
  // the digits CPython's shortest-repr produces (both use the same round-trip-shortest goal).
  let mantissa = '0'
  let exp10 = 0
  for (let precision = 0; precision <= 17; precision++) {
    const s = x.toExponential(precision)
    if (Number(s) === x) {
      const m = /^(\d)(?:\.(\d+))?e([+-]\d+)$/.exec(s)
      if (m) {
        mantissa = m[1] + (m[2] ?? '')
        exp10 = Number(m[3])
      }
      break
    }
  }
  // Trailing zeros in the significand never change the value; drop them so 5e-05's mantissa is
  // "5", not "50", matching the minimal form Python prints.
  mantissa = mantissa.replace(/0+$/, '')
  if (mantissa === '') mantissa = '0'
  const digits = mantissa.length

  // Python switches to scientific notation when the leading digit's exponent is < -4 or >= 16.
  if (exp10 < -4 || exp10 >= 16) {
    const m = digits > 1 ? `${mantissa[0]}.${mantissa.slice(1)}` : mantissa
    const expSign = exp10 < 0 ? '-' : '+'
    const expDigits = Math.abs(exp10).toString().padStart(2, '0')
    return `${m}e${expSign}${expDigits}`
  }
  if (exp10 >= 0) {
    // Fixed-point with an integer part of (exp10 + 1) digits.
    const intLen = exp10 + 1
    if (digits <= intLen) {
      // All significant digits are in the integer part; pad with zeros and add the float ".0"
      // tail Python always shows for an integral float (repr(100.0) == "100.0").
      return `${mantissa}${'0'.repeat(intLen - digits)}.0`
    }
    return `${mantissa.slice(0, intLen)}.${mantissa.slice(intLen)}`
  }
  // -4 <= exp10 < 0: a leading-zero decimal like 0.0001 .. 0.00099.
  return `0.${'0'.repeat(-exp10 - 1)}${mantissa}`
}

// CPython `repr(float)` for any finite double (the json.dumps float form). Handles sign and the
// signed zeros (repr(-0.0) == "-0.0") before delegating to the magnitude formatter.
export function pythonFloatRepr(value: number): string {
  if (Object.is(value, -0)) return '-0.0'
  if (value === 0) return '0.0'
  return value < 0 ? `-${pythonFloatReprNonNeg(-value)}` : pythonFloatReprNonNeg(value)
}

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

// Format a finite JS number the way the Python json encoder would. JSON has no int/float
// distinction, so the rule is:
//   * a value tagged JsonFloat (it parsed from a '.'/'e' lexeme, i.e. a Python float) ALWAYS
//     uses float.__repr__ - even when integral (0.0, 1.0, 100.0) - via pythonFloatRepr.
//   * an UNtagged integral number is a Python int and serializes BARE ("0", "3", "-7"); but a
//     non-safe integer (|x| > 2^53-1) cannot round-trip through a JS double, so a precision-lost
//     token-count/epoch-ns would hash differently than Python's exact int - reject it loudly at
//     sign/verify rather than emit a silently-wrong canonical string (BV-061).
//   * an UNtagged non-integral number can only have come from a float lexeme, so it uses
//     float.__repr__ too (fixing the JS exponent-threshold divergence behind sub-$0.0001 costs).
// A non-finite number is not valid JSON and is rejected by the caller before it reaches here.
function encodeNumber(value: number): string {
  if (Number.isInteger(value)) {
    if (!Number.isSafeInteger(value)) {
      throw new Error(
        `canonicalJson: integer ${value} exceeds the safe-integer range and cannot round-trip; reject rather than hash a precision-lost value`,
      )
    }
    // A safe integral double prints the same as the Python int (no decimal point), but -0 must
    // collapse to "0" exactly like json.dumps(int) (Python never produces "-0" for an int).
    return Object.is(value, -0) ? '0' : String(value)
  }
  // Non-integral => it came from a float lexeme; render with Python's float repr.
  return pythonFloatRepr(value)
}

// Produce the canonical JSON encoding of `obj`: recursively sorted object keys, no
// whitespace, ensure_ascii string escaping, Python-parity number formatting. Designed to
// equal, byte-for-byte, Python's
//   json.dumps(obj, sort_keys=True, separators=(",",":"))
// for the JSON value space these envelopes use (objects, arrays, strings, booleans, null,
// integers, and finite floats). Throws on values JSON cannot represent (undefined, functions,
// NaN/Infinity, BigInt, a non-safe integer) so a malformed payload fails loudly at sign/verify
// time rather than silently producing a non-matching hash.
export function canonicalJson(obj: unknown): string {
  if (obj === null) return 'null'
  // A float-tagged number: always the Python float repr, regardless of integrality.
  if (obj instanceof JsonFloat) {
    const n = obj.value
    if (!Number.isFinite(n)) {
      throw new Error('canonicalJson: non-finite number is not valid JSON')
    }
    return pythonFloatRepr(n)
  }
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

// Parse a JSON document while PRESERVING the int-vs-float distinction the way Python does, so a
// payload re-canonicalized here hashes byte-identically to the backend that signed it from an
// in-memory dict of Python ints and floats. A number whose source lexeme has a '.' or an
// exponent is a float and is wrapped in JsonFloat; an integer-shaped lexeme stays a bare number
// (and is range-checked to a safe integer, since |x| > 2^53-1 cannot round-trip a JS double).
//
// Implemented as a small recursive-descent parser rather than JSON.parse-with-reviver because
// the source-text reviver (the only way JSON.parse exposes a number's lexeme) is Node >= 21,
// while the CLI supports Node >= 20; this parser is self-contained and version-independent.
// Strings/escapes/structure follow the JSON grammar exactly, so any other content parses the
// same as JSON.parse.
export function parseCanonicalJson(text: string): unknown {
  let i = 0
  const n = text.length

  function error(msg: string): never {
    throw new SyntaxError(`parseCanonicalJson: ${msg} at position ${i}`)
  }
  function skipWs(): void {
    while (i < n) {
      const c = text.charCodeAt(i)
      // space, tab, newline, carriage return
      if (c === 0x20 || c === 0x09 || c === 0x0a || c === 0x0d) i++
      else break
    }
  }
  function parseValue(): unknown {
    skipWs()
    if (i >= n) error('unexpected end of input')
    const c = text[i]
    if (c === '{') return parseObject()
    if (c === '[') return parseArray()
    if (c === '"') return parseString()
    if (c === '-' || (c >= '0' && c <= '9')) return parseNumber()
    if (text.startsWith('true', i)) {
      i += 4
      return true
    }
    if (text.startsWith('false', i)) {
      i += 5
      return false
    }
    if (text.startsWith('null', i)) {
      i += 4
      return null
    }
    error(`unexpected token '${c}'`)
  }
  function parseObject(): Record<string, unknown> {
    i++ // consume '{'
    const obj: Record<string, unknown> = {}
    skipWs()
    if (text[i] === '}') {
      i++
      return obj
    }
    for (;;) {
      skipWs()
      if (text[i] !== '"') error('expected string key')
      const key = parseString()
      skipWs()
      if (text[i] !== ':') error("expected ':'")
      i++
      obj[key] = parseValue()
      skipWs()
      const ch = text[i]
      if (ch === ',') {
        i++
        continue
      }
      if (ch === '}') {
        i++
        return obj
      }
      error("expected ',' or '}'")
    }
  }
  function parseArray(): unknown[] {
    i++ // consume '['
    const arr: unknown[] = []
    skipWs()
    if (text[i] === ']') {
      i++
      return arr
    }
    for (;;) {
      arr.push(parseValue())
      skipWs()
      const ch = text[i]
      if (ch === ',') {
        i++
        continue
      }
      if (ch === ']') {
        i++
        return arr
      }
      error("expected ',' or ']'")
    }
  }
  function parseString(): string {
    i++ // consume opening quote
    let out = ''
    for (;;) {
      if (i >= n) error('unterminated string')
      const ch = text[i++]
      if (ch === '"') return out
      if (ch === '\\') {
        const esc = text[i++]
        switch (esc) {
          case '"':
            out += '"'
            break
          case '\\':
            out += '\\'
            break
          case '/':
            out += '/'
            break
          case 'b':
            out += '\b'
            break
          case 'f':
            out += '\f'
            break
          case 'n':
            out += '\n'
            break
          case 'r':
            out += '\r'
            break
          case 't':
            out += '\t'
            break
          case 'u': {
            const hex = text.slice(i, i + 4)
            if (!/^[0-9a-fA-F]{4}$/.test(hex)) error('bad \\u escape')
            out += String.fromCharCode(parseInt(hex, 16))
            i += 4
            break
          }
          default:
            error(`bad escape '\\${esc}'`)
        }
      } else {
        out += ch
      }
    }
  }
  function parseNumber(): number | JsonFloat {
    const start = i
    if (text[i] === '-') i++
    while (i < n && text[i] >= '0' && text[i] <= '9') i++
    let isFloat = false
    if (text[i] === '.') {
      isFloat = true
      i++
      while (i < n && text[i] >= '0' && text[i] <= '9') i++
    }
    if (text[i] === 'e' || text[i] === 'E') {
      isFloat = true
      i++
      if (text[i] === '+' || text[i] === '-') i++
      while (i < n && text[i] >= '0' && text[i] <= '9') i++
    }
    const lexeme = text.slice(start, i)
    const value = Number(lexeme)
    if (!Number.isFinite(value)) error(`number '${lexeme}' is not finite`)
    if (isFloat) return new JsonFloat(value)
    // An integer-shaped lexeme is a Python int. Range-check to a safe integer so a token count /
    // epoch-ns beyond 2^53 fails loudly here rather than hashing a silently-rounded value.
    if (!Number.isSafeInteger(value)) {
      error(`integer '${lexeme}' exceeds the safe-integer range and cannot round-trip a JS double`)
    }
    return value
  }

  const result = parseValue()
  skipWs()
  if (i !== n) error('trailing content after JSON value')
  return result
}

// Pretty-print a value parsed by parseCanonicalJson back to JSON text WITHOUT losing the
// int-vs-float distinction. This is the lossless counterpart the artifact writers need: the
// transport (api.ts) and the file writers round-trip a signed envelope through JSON.parse +
// JSON.stringify, and plain JSON.stringify collapses an integral float (0.0 -> 0, 1.0 -> 1),
// which then fails offline verification because the backend signed over "0.0" (BV-001). A
// JsonFloat is emitted with its Python-parity float repr; everything else matches JSON.stringify
// with the given indent. Use this to persist a parsed envelope (see receipt export / prove --out).
//
// NOTE: callers that want a lossless artifact must PARSE the backend response with
// parseCanonicalJson (so floats are tagged) before handing it here; a value parsed by plain
// JSON.parse has already lost the distinction and nothing downstream can recover it.
export function stringifyPreservingFloats(value: unknown, indent = 2): string {
  const pad = indent > 0 ? ' '.repeat(indent) : ''
  const nl = indent > 0 ? '\n' : ''
  const sep = indent > 0 ? ': ' : ':'

  function emit(v: unknown, depth: number): string {
    if (v instanceof JsonFloat) {
      if (!Number.isFinite(v.value)) throw new Error('stringifyPreservingFloats: non-finite number')
      return pythonFloatRepr(v.value)
    }
    if (v === null) return 'null'
    const t = typeof v
    if (t === 'number') {
      const num = v as number
      if (!Number.isFinite(num)) throw new Error('stringifyPreservingFloats: non-finite number')
      return Number.isInteger(num) ? (Object.is(num, -0) ? '0' : String(num)) : pythonFloatRepr(num)
    }
    if (t === 'string') return JSON.stringify(v)
    if (t === 'boolean') return v ? 'true' : 'false'
    const childPad = pad.repeat(depth + 1)
    const closePad = pad.repeat(depth)
    if (Array.isArray(v)) {
      if (v.length === 0) return '[]'
      const items = v.map((item) => childPad + emit(item === undefined ? null : item, depth + 1))
      return '[' + nl + items.join(',' + nl) + nl + closePad + ']'
    }
    if (t === 'object') {
      const entries = Object.entries(v as Record<string, unknown>).filter(([, val]) => val !== undefined)
      if (entries.length === 0) return '{}'
      const parts = entries.map(([k, val]) => childPad + JSON.stringify(k) + sep + emit(val, depth + 1))
      return '{' + nl + parts.join(',' + nl) + nl + closePad + '}'
    }
    // undefined / function / symbol have no JSON form; match JSON.stringify (drop at top level).
    return 'null'
  }

  return emit(value, 0)
}

// Deep-clone `value`, replacing every JsonFloat marker with its plain JS number. The
// float-preserving parser is needed ONLY to recompute a byte-identical hash; once verification
// is done, the human/--json render of the payload wants ordinary numbers (a JsonFloat would
// otherwise serialize as {"value": 42.5} and read as NaN through a `typeof === 'number'` guard).
// Structure (objects/arrays/strings/booleans/null) is preserved exactly.
export function unwrapJsonFloats(value: unknown): unknown {
  if (value instanceof JsonFloat) return value.value
  if (Array.isArray(value)) return value.map((item) => unwrapJsonFloats(item))
  if (value && typeof value === 'object') {
    const out: Record<string, unknown> = {}
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      out[k] = unwrapJsonFloats(v)
    }
    return out
  }
  return value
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

// BV-018: the per-org key is HMAC(BYTE_SECRET, "byte-attest-org-<id>") = 32 RAW BYTES, surfaced by
// the backend as 64 hex chars (verify_key_material_for_org.key_hex) and HMAC'd/fingerprinted as the
// RAW BYTES. A 64-hex key MUST therefore be decoded to bytes here, or the fingerprint/signature can
// never match a real backend artifact. A non-hex key (a self-signed test key, or the gateway-key
// fallback that is expected to fail the fingerprint check anyway) is treated as UTF-8 (old behavior).
function orgKeyBytes(orgKey: string): Buffer {
  return /^[0-9a-fA-F]{64}$/.test(orgKey) ? Buffer.from(orgKey, 'hex') : Buffer.from(orgKey, 'utf8')
}

// key_fingerprint = first 16 hex chars of sha256(per-org key BYTES).
export function keyFingerprint(orgKey: string): string {
  return createHash('sha256').update(orgKeyBytes(orgKey)).digest('hex').slice(0, 16)
}

// v1 signature = HMAC-SHA256 hex over the payload_sha256 string using the per-org key BYTES.
export function signPayloadHash(payloadSha256: string, orgKey: string): string {
  return createHmac('sha256', orgKeyBytes(orgKey)).update(payloadSha256, 'utf8').digest('hex')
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
  // Accept any outer schema the backend signs under HMAC v1 (the whole per-artifact family),
  // and refuse anything else rather than verify it under the wrong assumption. A future Ed25519
  // verifier slots in by branching on a new schema here.
  if (!SUPPORTED_ATTESTATION_SCHEMAS.has(env.schema_version)) {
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
