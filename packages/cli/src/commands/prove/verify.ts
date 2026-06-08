import { readFileSync } from 'node:fs'

import { Args, Flags } from '@oclif/core'

import { BaseCommand } from '../../base'
import { type AttestationEnvelope, verifyEnvelope } from '../../lib/attest'
import { ByteError } from '../../lib/errors'
import * as ui from '../../lib/ui'
import {
  fmtCi95,
  fmtReductionPct,
  type ProofPayload,
  proofHeadlineView,
  refusalReason,
  signatureLine,
} from './index'

// `bytevion prove verify <file>` - the OFFLINE skeptic's check for a proof exported by
// `bytevion prove --out`. It verifies the signed byte_attest envelope with the per-org key
// (recompute the payload hash, confirm it matches, recompute the signature, constant-time
// compare) using the SAME lib/attest verifier the backend signer mirrors - all with NO server
// round-trip, so it runs in CI behind an air gap.
//
// On success it prints `verified` plus the proof headline (the cost/latency reduction with their
// 95% CIs and n) so a reader confirms WHAT was attested, not just that a signature checked. On
// failure it names the precise reason (a tampered payload vs a wrong/failed key) and exits
// nonzero, which is what makes it a gate.
export default class ProveVerify extends BaseCommand {
  static description =
    'Verify a proof file OFFLINE: check the signed envelope with your per-org key and print the attested headline (cost/latency reduction + 95% CIs + n). Exits nonzero (CI-gateable) on a tampered payload or a bad/wrong key.'

  static examples = [
    '<%= config.bin %> prove verify proof.json',
    '<%= config.bin %> prove verify proof.json --key $BYTE_ORG_KEY',
    '<%= config.bin %> prove verify proof.json --json',
  ]

  static args = {
    file: Args.string({ description: 'Path to a proof JSON file exported by `bytevion prove --out`', required: true }),
  }

  static flags = {
    key: Flags.string({
      description: 'Per-org verification key (defaults to the stored Byte key for the active profile). Supply this to verify on a machine that never logged in.',
      env: 'BYTE_ORG_KEY',
    }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(ProveVerify)

    // The per-org key the proof signature is verified against: --key / $BYTE_ORG_KEY wins;
    // otherwise fall back to the stored Byte key for the active profile so the common "verify my
    // own proof" case needs no flag. No network call and no login is required - this command is
    // intentionally usable on an offline auditor's box, exactly like `receipt verify`.
    const orgKey = flags.key || this.optionalByteKey(flags)
    if (!orgKey) {
      throw new ByteError(
        'No verification key. Pass --key <org key> (or set BYTE_ORG_KEY), or run `bytevion login` so a Byte key is stored.',
        'BYTE_KEY_REQUIRED',
        4,
      )
    }

    const envelope = this.readEnvelope(args.file)
    const result = verifyEnvelope(envelope, orgKey)
    const payload = (envelope?.payload ?? {}) as ProofPayload

    // --json: a passing verdict returns the structured result (ok + the proof headline) on
    // stdout. A failing verdict throws a coded ByteError so oclif emits a machine-readable error
    // envelope AND exits nonzero - a CI gate branches on the exit code without parsing prose, and
    // the failure reason is carried in the message.
    if (this.jsonEnabled()) {
      if (!result.ok) {
        throw new ByteError(`proof verification failed: ${result.reason}`, 'BYTE_PROOF_INVALID', 1)
      }
      const v = proofHeadlineView(payload)
      return {
        ok: true,
        key_fingerprint: envelope.key_fingerprint,
        passed: payload.passed === true,
        n: v.n,
        cost_reduction_pct: payload?.aggregate?.cost_reduction_pct,
        latency_reduction_pct: payload?.aggregate?.latency_reduction_pct,
        cost_reduction_pct_ci95: payload?.ci?.cost_reduction_pct_ci95,
        latency_reduction_pct_ci95: payload?.ci?.latency_reduction_pct_ci95,
      }
    }

    if (result.ok) {
      const v = proofHeadlineView(payload)
      this.log('')
      this.log(`  ${ui.theme.ok('verified')}   ${ui.theme.muted(signatureLine(envelope))}`)
      // The attested headline so a reader sees WHAT verified, with n + CIs (never a bare number).
      this.log(
        `  cost ${fmtReductionPct(payload?.aggregate?.cost_reduction_pct)} ${fmtCi95(payload?.ci?.cost_reduction_pct_ci95)}` +
          ` · latency ${fmtReductionPct(payload?.aggregate?.latency_reduction_pct)} ${fmtCi95(payload?.ci?.latency_reduction_pct_ci95)}` +
          ` · n ${v.n}`,
      )
      // A verified envelope can still be a server REFUSAL (passed=false): the signature is valid,
      // but the proof did not clear the floor. Say so honestly rather than implying a win.
      if (payload.passed === true) {
        this.log(`  ${ui.theme.muted('Signature valid. Integrity of Byte\'s own measured proof, not provider-countersigned ground truth.')}`)
      } else {
        this.log(`  ${ui.theme.warn(`Signature valid, but this proof was refused: ${refusalReason(payload)}`)}`)
      }
      this.log('')
      return { ok: true, passed: payload.passed === true }
    }

    // Failure: distinguish a tampered payload from a wrong/failed key so the auditor knows which.
    if (result.reason === 'payload_hash_mismatch') {
      this.logToStderr(ui.theme.bad('proof verification failed: the payload was altered after signing (payload hash mismatch)'))
    } else if (result.reason === 'key_fingerprint_mismatch') {
      this.logToStderr(ui.theme.bad('proof verification failed: wrong key for this proof (key fingerprint mismatch)'))
    } else if (result.reason === 'signature_mismatch') {
      this.logToStderr(ui.theme.bad('proof verification failed: signature does not match (tampered signature or wrong key)'))
    } else {
      this.logToStderr(ui.theme.bad(`proof could not be verified (${result.reason})`))
    }
    // Nonzero exit so a CI gate fails. The message above already named the reason.
    return this.exit(1)
  }

  // Read + parse the proof envelope file. A missing file or non-JSON content is a clean usage
  // failure (exit 1) with a precise message, never an unhandled throw - a verifier must fail
  // loudly but gracefully.
  private readEnvelope(file: string): AttestationEnvelope {
    let raw: string
    try {
      raw = readFileSync(file, 'utf8')
    } catch {
      throw new ByteError(`Cannot read proof file: ${file}`, 'BYTE_PROOF_READ', 1)
    }
    try {
      return JSON.parse(raw) as AttestationEnvelope
    } catch {
      throw new ByteError(`Proof file is not valid JSON: ${file}`, 'BYTE_PROOF_PARSE', 1)
    }
  }
}
