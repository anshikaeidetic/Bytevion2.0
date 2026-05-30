import { Args, Flags } from '@oclif/core'

import { BaseCommand } from '../base'

export default class Run extends BaseCommand {
  static description = 'Send a one-off prompt through the Byte gateway using your Byte API key.'

  static examples = ['<%= config.bin %> run "summarize this release note"', '<%= config.bin %> run "hi" --model gpt-4o']

  static args = {
    prompt: Args.string({ description: 'The prompt to send', required: true }),
  }

  static flags = {
    model: Flags.string({ description: 'Model or Byte alias (default: auto — routes to your enabled model)', default: 'auto' }),
    'max-tokens': Flags.integer({ description: 'Maximum output tokens' }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(Run)
    const key = this.requireByteKey(flags)
    const body: Record<string, unknown> = { model: flags.model, messages: [{ role: 'user', content: args.prompt }] }
    if (flags['max-tokens'] !== undefined) body.max_tokens = flags['max-tokens']
    const res: any = await this.api(flags).chat(key, body)
    if (this.jsonEnabled()) return res
    const content = res.choices?.[0]?.message?.content ?? ''
    this.log(content)
    const u = res.usage ?? {}
    this.log('')
    this.log(`— ${u.prompt_tokens ?? 0} in / ${u.completion_tokens ?? 0} out tokens · model ${res.model ?? flags.model}`)
    return res
  }
}
