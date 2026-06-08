import { readFileSync } from 'node:fs'

import { Args } from '@oclif/core'

import { BaseCommand } from '../../base'
import { ByteError } from '../../lib/errors'
import { fmtUsd } from '../../lib/output'
import { type Receipt, type ReceiptCheckpointPayload } from '../../lib/receipt'
import * as ui from '../../lib/ui'

// `bytevion receipt share <file>` - print the chain tip plus a single, copy-pasteable
// attestation line. The head_hash pins the whole chain (every link feeds the tip), so a
// recipient can quote it, then run `bytevion receipt verify <file> --key <org key>` to
// confirm it OFFLINE. We deliberately print only the hash + headline numbers + the key
// fingerprint (which key to verify with), never any payload contents or the key itself.
export default class ReceiptShare extends BaseCommand {
  static description =
    'Print the receipt chain head hash and a one-line, copy-pasteable attestation (head hash, entry count, total saved, key fingerprint) that anyone can verify offline with `bytevion receipt verify`.'

  static examples = ['<%= config.bin %> receipt share receipt.json', '<%= config.bin %> receipt share receipt.json --json']

  static args = {
    file: Args.string({ description: 'Path to a receipt JSON file exported by `bytevion receipt export`', required: true }),
  }

  async run(): Promise<unknown> {
    const { args } = await this.parse(ReceiptShare)
    const receipt = this.readReceipt(args.file)

    const checkpoint = receipt.checkpoint ?? ({} as Receipt['checkpoint'])
    const payload = (checkpoint.payload ?? {}) as Partial<ReceiptCheckpointPayload>
    const headHash = String(payload.head_hash ?? '')
    const count = typeof payload.count === 'number' ? payload.count : Array.isArray(receipt.entries) ? receipt.entries.length : 0
    const savings = typeof payload.total_savings_usd === 'number' ? payload.total_savings_usd : 0
    const keyFp = String(checkpoint.key_fingerprint ?? receipt.org_fingerprint ?? '')
    const signedAt = String(checkpoint.signed_at ?? '')

    // The single line a user pastes into a PR, an invoice, or a chat. It states what is being
    // attested, the tip hash, the headline savings, and the key fingerprint so the reader
    // knows exactly which key reproduces it. Kept honest: integrity, not provider-countersigned.
    const line =
      `Byte receipt: ${count} entr${count === 1 ? 'y' : 'ies'}, saved ${fmtUsd(savings)}, ` +
      `head ${headHash || '(none)'}${keyFp ? ` (key ${keyFp})` : ''}. ` +
      'Verify offline: bytevion receipt verify <file>.'

    if (this.jsonEnabled()) {
      return { head_hash: headHash, count, total_savings_usd: savings, key_fingerprint: keyFp, signed_at: signedAt, attestation: line }
    }

    // Headline block, then the paste line on its own row so it copies cleanly without the
    // surrounding chrome.
    this.log('')
    this.log(`  ${ui.theme.bold('Head hash')}   ${ui.theme.accent(headHash || '(none)')}`)
    this.log(`  ${ui.theme.bold('Entries')}     ${count}`)
    this.log(`  ${ui.theme.bold('Saved')}       ${fmtUsd(savings)}`)
    if (keyFp) this.log(`  ${ui.theme.bold('Key')}         ${keyFp}`)
    if (signedAt) this.log(`  ${ui.theme.bold('Signed')}      ${signedAt}`)
    this.log('')
    this.log(`  ${ui.theme.muted('Attestation (copy/paste):')}`)
    this.log(`  ${line}`)
    return { head_hash: headHash, count, total_savings_usd: savings, key_fingerprint: keyFp, attestation: line }
  }

  // Read + parse the receipt file. Missing/garbage content is a clean exit-1 usage error.
  private readReceipt(file: string): Receipt {
    let raw: string
    try {
      raw = readFileSync(file, 'utf8')
    } catch {
      throw new ByteError(`Cannot read receipt file: ${file}`, 'BYTE_RECEIPT_READ', 1)
    }
    try {
      return JSON.parse(raw) as Receipt
    } catch {
      throw new ByteError(`Receipt file is not valid JSON: ${file}`, 'BYTE_RECEIPT_PARSE', 1)
    }
  }
}
