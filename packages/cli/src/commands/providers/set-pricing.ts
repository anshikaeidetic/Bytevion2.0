import { Args, Flags } from '@oclif/core'

import { BaseCommand } from '../../base'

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

    const input = Number(flags.input)
    const output = Number(flags.output)
    if (!Number.isFinite(input) || input < 0) return this.error('--input must be a non-negative number (USD per million tokens).', { exit: 2 })
    if (!Number.isFinite(output) || output < 0) return this.error('--output must be a non-negative number (USD per million tokens).', { exit: 2 })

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
