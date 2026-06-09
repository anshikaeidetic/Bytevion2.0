import { readFileSync } from 'node:fs'

import { Args, Flags } from '@oclif/core'

import { BaseCommand } from '../../base'
import { parseCanonicalJson } from '../../lib/attest'
import { fetchOrgVerifyKey } from '../../lib/attest-key'
import { profileName } from '../../lib/config'
import { getToken } from '../../lib/credentials'
import { ByteError } from '../../lib/errors'
import { fmtUsd } from '../../lib/output'
import { type Receipt, verifyReceipt } from '../../lib/receipt'
import * as ui from '../../lib/ui'

// `bytevion receipt verify <file>` - the OFFLINE skeptic's check. Reads a receipt exported
// by `receipt export`, recomputes the entire hash chain link by link, and verifies the
// signed checkpoint envelope with the per-org key - all with NO server round-trip, so it
// runs in CI behind an air gap. Exits nonzero on ANY failure (broken chain or bad
// signature), which is what makes it a gate; on a broken chain it names the exact seq.
export default class ReceiptVerify extends BaseCommand {
  static description =
    'Verify a receipt file OFFLINE: recompute the hash chain link by link and check the signed checkpoint with your per-org key. Exits nonzero (CI-gateable) on a broken chain or a bad signature and pinpoints the first broken link.'

  static examples = [
    '<%= config.bin %> receipt verify receipt.json',
    '<%= config.bin %> receipt verify receipt.json --key $BYTE_ORG_KEY',
    '<%= config.bin %> receipt verify receipt.json --json',
  ]

  static args = {
    file: Args.string({ description: 'Path to a receipt JSON file exported by `bytevion receipt export`', required: true }),
  }

  static flags = {
    key: Flags.string({
      description: 'Per-org verification key (defaults to the stored Byte key for the active profile). Supply this to verify on a machine that never logged in.',
      env: 'BYTE_ORG_KEY',
    }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(ReceiptVerify)

    // The per-org key the checkpoint signature is verified against. Resolution order:
    //   1) --key / $BYTE_ORG_KEY: an explicit key wins, so an air-gapped auditor with no login
    //      can verify offline with the org's exported verify key (no network is touched).
    //   2) the authenticated org verify key fetched from the backend: the checkpoint is signed
    //      with the org's per-org HMAC key (NOT the stored byte_sk_live_ gateway key), so the
    //      default path asks the control plane for the right key whose fingerprint matches.
    //   3) the stored gateway key as a last resort (older backend / offline) so behavior never
    //      regresses below today's, even though that key may not match the signing fingerprint.
    const orgKey = await this.resolveVerifyKey(flags)
    if (!orgKey) {
      throw new ByteError(
        'No verification key. Pass --key <org key> (or set BYTE_ORG_KEY), or run `bytevion login` so the org verify key can be fetched.',
        'BYTE_KEY_REQUIRED',
        4,
      )
    }

    const receipt = this.readReceipt(args.file)
    const result = verifyReceipt(receipt, orgKey)

    // --json: a passing verdict returns the full structured result (ok, reason, recomputed
    // totals, headHash) on stdout. A failing verdict throws a coded ByteError so oclif emits
    // a machine-readable error envelope AND exits nonzero - a CI gate branches on the exit
    // code without parsing prose, and the failure reason + seq are carried in the code/message.
    if (this.jsonEnabled()) {
      if (!result.ok) {
        const where = result.brokenAt !== undefined ? ` at seq ${result.brokenAt}` : ''
        throw new ByteError(`receipt verification failed: ${result.reason}${where}`, 'BYTE_RECEIPT_INVALID', 1)
      }
      return result
    }

    if (result.ok) {
      this.log(
        `${ui.theme.ok('chain intact')}, saved ${ui.theme.bold(fmtUsd(result.totalSavingsUsd))} across ${result.count}` +
          `, regressed ${result.regressedCount}`,
      )
      this.log(
        ui.theme.muted(
          'Integrity-verifiable (HMAC): the chain and checkpoint are unaltered and internally consistent. Not a non-repudiation signature and not provider-countersigned cost.',
        ),
      )
      return result
    }

    // Failure: pinpoint a broken chain link by seq, or report the checkpoint failure reason.
    if (result.reason === 'chain_broken') {
      this.logToStderr(ui.theme.bad(`chain broken at seq ${result.brokenAt}`))
    } else if (result.reason === 'head_hash_mismatch') {
      this.logToStderr(ui.theme.bad('chain broken: the signed checkpoint does not match the chain tip (head_hash mismatch)'))
    } else if (result.reason.startsWith('checkpoint_')) {
      this.logToStderr(ui.theme.bad(`checkpoint verification failed (${result.reason.slice('checkpoint_'.length)})`))
    } else {
      this.logToStderr(ui.theme.bad(`receipt could not be verified (${result.reason})`))
    }
    // Nonzero exit so a CI gate fails. Exit code 1 is the generic failure; the message above
    // already pinpointed where.
    return this.exit(1)
  }

  // Resolve the per-org verification key (see run() for the resolution order). The backend
  // fetch is attempted only when no explicit --key was given AND a control-plane token is
  // available; it never blocks the offline --key path and never throws (degrades to the stored
  // gateway key). Synchronous BYTE_ORG_KEY/--key resolution stays first so an air-gapped box
  // verifies with no network at all.
  private async resolveVerifyKey(flags: Record<string, any>): Promise<string | undefined> {
    if (flags.key) return flags.key as string
    // No explicit key: try the authenticated org verify key (the one whose fingerprint matches
    // the checkpoint). Only when a token is stored, so an unauthenticated offline box skips
    // straight to the local fallback instead of a pointless 401 round-trip.
    if (this.hasStoredToken(flags)) {
      const fetched = await fetchOrgVerifyKey(this.api(flags))
      if (fetched?.key) return fetched.key
    }
    // Last resort: the stored gateway key (may not match the signing fingerprint, but never
    // worse than the prior behavior).
    return this.optionalByteKey(flags)
  }

  // True when a control-plane token is stored for the active profile, so a backend verify-key
  // fetch is worth attempting (otherwise we skip the network and use the local fallback).
  private hasStoredToken(flags: Record<string, any>): boolean {
    return Boolean(getToken(profileName(flags.profile)))
  }

  // Read and parse the receipt file. A missing file or non-JSON content is a clean usage
  // failure (exit 1) with a precise message, never an unhandled throw - a verifier must fail
  // loudly but gracefully. Uses the float-preserving parser so a checkpoint/entry cost that the
  // backend held as a Python float (0.0, 1.0, a sub-$0.0001 micro-cost) re-canonicalizes to the
  // SAME bytes the backend signed - the plain JSON.parse erased the int/float distinction and
  // changed the hash (BV-034).
  private readReceipt(file: string): Receipt {
    let raw: string
    try {
      raw = readFileSync(file, 'utf8')
    } catch {
      throw new ByteError(`Cannot read receipt file: ${file}`, 'BYTE_RECEIPT_READ', 1)
    }
    try {
      return parseCanonicalJson(raw) as Receipt
    } catch {
      throw new ByteError(`Receipt file is not valid JSON: ${file}`, 'BYTE_RECEIPT_PARSE', 1)
    }
  }
}
