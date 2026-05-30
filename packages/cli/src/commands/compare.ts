import { Args, Flags } from '@oclif/core'

import { BaseCommand } from '../base'
import { interactive } from '../lib/tty'
import * as ui from '../lib/ui'

const num = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) ? v : Number(v) || 0)
const usd = (v: unknown): string => `$${num(v).toFixed(6)}`
const tokensOf = (m: any): number => num(m?.tokens_in) + num(m?.tokens_out)
const pad = (s: string, n: number): string => s.padEnd(n)

const QUALITY_PASS = new Set(['quality_held', 'quality_improved', 'passed_verification'])

// The gateway scores each lane's quality in isolation; a soft "failed_verification" means
// an automated claim check was inconclusive, not that the answer is wrong or worse than
// direct. Render it as unverified rather than a scary raw state.
const qualityLabel = (s: string): string => {
  switch (s) {
    case 'quality_held':
    case 'quality_improved':
    case 'passed_verification':
      return 'held'
    case 'failed_verification':
      return 'unverified (auto-check inconclusive)'
    case 'review':
      return 'needs review'
    case 'failed_guard':
      return 'failed — output unusable'
    case 'not_measured':
      return 'not measured'
    default:
      return s
  }
}

const verdictLine = (dominance: string, quality: string, savingsPct: number, latencySaved: number): string => {
  const cheaper = savingsPct > 0
  const faster = latencySaved > 0
  const held = QUALITY_PASS.has(quality)
  if (dominance === 'dominant') return ui.theme.ok('Byte wins — cheaper, faster, quality held')
  if (dominance === 'regressed') return ui.theme.bad('Regressed — direct was the better choice here')
  if (cheaper || faster) {
    const wins = [cheaper ? `${savingsPct.toFixed(0)}% cheaper` : '', faster ? `${Math.abs(latencySaved)}ms faster` : ''].filter(Boolean).join(', ')
    return ui.theme.ok(`Byte wins — ${wins}`) + (held ? '' : ui.theme.muted(' · quality unverified'))
  }
  return ui.theme.muted('Neutral — no clear difference')
}

export default class Compare extends BaseCommand {
  static description = 'Prove the win: run a prompt direct vs through Byte and compare cost, latency, and quality.'

  static examples = [
    '<%= config.bin %> compare "Summarize the latest release notes"',
    '<%= config.bin %> compare "Refactor this function" --model byte-2-deepseek-chat',
  ]

  static args = {
    prompt: Args.string({ description: 'Prompt to run on both lanes', required: true }),
  }

  static flags = {
    model: Flags.string({ description: 'Model id (byte alias) or "auto"', default: 'auto' }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(Compare)
    this.requireToken(flags)
    const api = this.api(flags)
    const body = { messages: [{ role: 'user', content: args.prompt }], model: flags.model }

    const panels: Record<string, any> = {}
    const spin = !this.jsonEnabled() && interactive() ? await ui.spinner() : null
    spin?.start('Running the prompt direct and through Byte…')
    try {
      for await (const event of api.compareStream(body)) {
        const panel = String(event?.panel || '')
        if (event?.metrics && (panel === 'direct' || panel === 'byte')) panels[panel] = event.metrics
      }
    } finally {
      spin?.stop('Comparison complete')
    }

    const direct = panels.direct || {}
    const byte = panels.byte || {}
    const summary = byte.compare_summary || {}

    if (this.jsonEnabled()) return { direct, byte, summary }

    if (!panels.direct && !panels.byte) {
      this.log('No comparison result was produced. Make sure a provider and model alias are configured (`byte setup`).')
      return { direct, byte, summary }
    }

    const savings = num(summary.savings_usd ?? byte.savings_usd)
    const savingsPct = num(byte.savings_pct)
    const latencySaved = num(summary.latency_saved_ms ?? byte.latency_saved_ms)
    const dominance = String(byte.dominance_status || summary.dominance_status || 'n/a')
    const quality = String(byte.quality_guard_state || 'not_measured')

    this.log('')
    this.log(`  ${pad('', 16)}${pad('Direct', 18)}Byte`)
    this.log(`  ${pad('Cost', 16)}${pad(usd(direct.cost_usd), 18)}${usd(byte.cost_usd)}`)
    this.log(`  ${pad('Latency (ms)', 16)}${pad(String(num(direct.latency_ms)), 18)}${num(byte.latency_ms)}`)
    this.log(`  ${pad('Tokens', 16)}${pad(String(tokensOf(direct)), 18)}${tokensOf(byte)}`)
    this.log('')
    const sign = latencySaved >= 0 ? '−' : '+'
    this.log(`  Savings    ${usd(savings)} (${savingsPct.toFixed(1)}%)`)
    this.log(`  Latency    ${sign}${Math.abs(latencySaved)} ms`)
    this.log(`  Quality    ${qualityLabel(quality)}`)
    this.log(`  Verdict    ${verdictLine(dominance, quality, savingsPct, latencySaved)}`)
    this.log('')

    return { direct, byte, summary }
  }
}
