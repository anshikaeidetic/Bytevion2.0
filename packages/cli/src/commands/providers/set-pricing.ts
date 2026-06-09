import { Args, Flags } from '@oclif/core'

import { BaseCommand } from '../../base'
import { ByteError } from '../../lib/errors'

// Upper bound on a per-million-token price (USD). Real frontier models top out well under $1,000/M;
// a value above this is almost always a units mistake (e.g. a per-token price entered as per-million,
// or a typo), and a $0 price silently zeroes every savings calculation. BV-031: we require a price
// strictly in (0, cap]. Exported so the bound is visible to tests and callers.
export const MAX_PRICE_PER_MTOK = 100_000

// Validate one price field (USD per million tokens): must be a finite number strictly greater than
// zero and no larger than the cap. Throws a usage error (exit 2) naming the field otherwise.
// Exported for unit tests.
export function validatePrice(label: string, value: number): number {
  if (!Number.isFinite(value)) {
    throw new ByteError(`--${label} must be a number (USD per million tokens).`, 'BYTE_PRICING_INVALID', 2)
  }
  if (value <= 0) {
    throw new ByteError(`--${label} must be greater than 0 (a $0 price would zero out every savings calculation).`, 'BYTE_PRICING_INVALID', 2)
  }
  if (value > MAX_PRICE_PER_MTOK) {
    throw new ByteError(
      `--${label} ($${value}/M) exceeds the $${MAX_PRICE_PER_MTOK}/M cap. Prices are USD per MILLION tokens; check the units.`,
      'BYTE_PRICING_INVALID',
      2,
    )
  }
  return value
}

export default class ProvidersSetPricing extends BaseCommand {
  static description =
    'Set verified manual pricing (USD per million tokens) on a model so cost/savings compare works for custom-provider models.'

  static examples = [
    '<%= config.bin %> providers set-pricing 42 --input 0.27 --output 1.10',
  ]

  static args = {
    'model-id': Args.integer({ description: 'Model id (see `bytevion providers show <connection-id>`)', required: true }),
  }

  static flags = {
    input: Flags.string({ description: 'Input price in USD per million tokens', required: true }),
    output: Flags.string({ description: 'Output price in USD per million tokens', required: true }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(ProvidersSetPricing)
    await this.requireToken(flags)

    // BV-031: require each price strictly in (0, cap]. The old check allowed 0 (which zeroes every
    // savings calc) and any unbounded value (a per-token figure entered as per-million skews savings).
    const input = validatePrice('input', Number(flags.input))
    const output = validatePrice('output', Number(flags.output))

    // Almost every provider prices output tokens at or above input tokens. input > output is
    // usually a swapped --input/--output, which would skew every savings calculation, so warn
    // (to stderr; never under --json) without blocking — a few models genuinely invert this.
    if (input > output && !this.jsonEnabled()) {
      this.logToStderr(`Warning: input price ($${input}/M) is higher than output ($${output}/M). Most providers charge more for output. Did you swap --input and --output?`)
    }

    const id = args['model-id']
    const res: any = await this.api(flags).modelSetPricing(id, input, output)
    if (this.jsonEnabled()) return res
    this.log(`Set pricing on model ${id}: input $${input}/M, output $${output}/M. Comparison/savings now available for it.`)
    return res
  }
}
