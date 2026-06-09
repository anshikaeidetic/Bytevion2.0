import type { ByteApi } from './api'

// The per-org verification key the offline attest verifiers (receipt / prove) need.
//
// THE PROBLEM (BV-018): the envelope is signed with the org's per-org HMAC key, which the
// backend derives as HMAC(BYTE_SECRET, "byte-attest-org-<id>"). That key is NOT the stored
// `byte_sk_live_` gateway key - so falling back to the gateway key gives a fingerprint that
// never matches, and the DEFAULT (no --key) verify always failed with key_fingerprint_mismatch.
//
// THE FIX: when the caller did not pass --key, fetch the org's verify key from the AUTHENTICATED
// backend (the server already holds the per-org secret and returns the derived verify key +
// fingerprint for the caller's org). This makes the common "verify my own artifact" path work
// out of the box. It degrades gracefully: if the endpoint is absent (older backend), or the
// caller is not authenticated, or the network is down, it returns undefined and the command
// falls back to the stored gateway key (so an air-gapped `--key` workflow is unaffected).

// The shape the backend `GET /api/v1/attest/verify-key` returns for the authenticated org.
export interface OrgVerifyKey {
  // The raw per-org HMAC key string the verifier consumes (same opaque-string contract as --key).
  key: string
  // First 16 hex chars of sha256(key): a non-secret id the caller can sanity-check against the
  // envelope's key_fingerprint before verifying.
  fingerprint: string
}

// Fetch the authenticated org's verify key, or undefined when it cannot be obtained for ANY
// reason (no such endpoint, not signed in, offline, malformed response). Never throws: a verify
// command must keep working offline with --key even when the control plane is unreachable.
export async function fetchOrgVerifyKey(api: ByteApi): Promise<OrgVerifyKey | undefined> {
  try {
    const res = await api.request<unknown>('GET', '/api/v1/attest/verify-key')
    if (!res || typeof res !== 'object') return undefined
    const obj = res as Record<string, unknown>
    // Accept either {key, fingerprint} or {verify_key, key_fingerprint} so the CLI tolerates
    // the backend's naming without a lockstep release.
    // BV-018: the backend returns the raw per-org key as `key_hex` (verify_key_material_for_org); read
    // it first. Tolerate `key`/`verify_key` aliases too so the CLI never needs a lockstep release.
    const key =
      typeof obj.key_hex === 'string'
        ? obj.key_hex
        : typeof obj.key === 'string'
          ? obj.key
          : typeof obj.verify_key === 'string'
            ? obj.verify_key
            : ''
    const fingerprint =
      typeof obj.fingerprint === 'string'
        ? obj.fingerprint
        : typeof obj.key_fingerprint === 'string'
          ? obj.key_fingerprint
          : ''
    if (!key) return undefined
    return { key, fingerprint }
  } catch {
    // 401/403/404/offline all collapse to "use the local fallback instead".
    return undefined
  }
}
