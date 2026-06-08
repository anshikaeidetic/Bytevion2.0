import { writeFileSync } from 'node:fs'

import { Flags } from '@oclif/core'

import { BaseCommand } from '../../base'
import * as ui from '../../lib/ui'

// `bytevion receipt export` - pull the org's signed receipt: the append-only economic
// hash chain + its signed checkpoint envelope, over an optional [since, until) window.
// The bytes are exactly what `bytevion receipt verify` recomputes offline, so this is the
// portable artifact a skeptic (or a CI job) checks with no server access.
export default class ReceiptExport extends BaseCommand {
  static description =
    'Export the signed receipt for your org: an append-only hash chain over the raw/byte/savings economic record plus a signed checkpoint. Write it to a file with --out or pipe stdout, then verify it offline with `bytevion receipt verify`.'

  static examples = [
    '<%= config.bin %> receipt export --out receipt.json',
    '<%= config.bin %> receipt export --since 2026-06-01 --until 2026-06-08 --out june.json',
    '<%= config.bin %> receipt export --json > receipt.json',
  ]

  static flags = {
    since: Flags.string({ description: 'Only include entries at or after this ISO date/time (e.g. 2026-06-01)' }),
    until: Flags.string({ description: 'Only include entries strictly before this ISO date/time' }),
    out: Flags.string({ char: 'o', description: 'Write the receipt JSON to this file instead of stdout' }),
  }

  async run(): Promise<unknown> {
    const { flags } = await this.parse(ReceiptExport)
    const token = await this.requireToken(flags)
    // The receipt is org-scoped observability, so it authenticates with the control token
    // (same as `requests`/`usage`); the server resolves the org and emits the canonical doc.
    const receipt: any = await this.api(flags).receiptExport(token, { since: flags.since, until: flags.until })

    // --json returns the receipt object verbatim so a machine consumer (or `> file`) gets
    // every byte the verifier needs, untouched.
    if (this.jsonEnabled()) return receipt

    // Pretty-print 2-space JSON for a file/stdout artifact. The chain hashes are computed
    // over CANONICAL json (no whitespace) by both sides, so pretty-printing the stored file
    // is purely cosmetic and never affects verification (verify re-canonicalizes each entry).
    const text = JSON.stringify(receipt, null, 2)

    if (flags.out) {
      writeFileSync(flags.out, text + '\n', { encoding: 'utf8' })
      const count = Array.isArray(receipt?.entries) ? receipt.entries.length : 0
      this.log(
        `${ui.theme.ok('Wrote')} ${ui.theme.accent(flags.out)} - ${count} entr${count === 1 ? 'y' : 'ies'}. ` +
          `Verify it offline with \`bytevion receipt verify ${flags.out}\`.`,
      )
      return receipt
    }

    // No --out: stream the document to stdout so it can be redirected or piped as-is.
    this.log(text)
    return receipt
  }
}
