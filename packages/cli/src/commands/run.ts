import { Args, Flags } from '@oclif/core'

import { BaseCommand } from '../base'
import { ByteError } from '../lib/errors'
import { accumulateToolCalls, terminalFinishReason } from './integrate'

export default class Run extends BaseCommand {
  static description = 'Send a one-off prompt through the Byte gateway using your Byte API key.'

  static examples = [
    '<%= config.bin %> run "summarize this release note"',
    '<%= config.bin %> run "hi" --model gpt-4o',
    '<%= config.bin %> run "what is the weather?" --tools \'[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]\' --tool-choice auto',
    '<%= config.bin %> run "write a haiku" --stream',
  ]

  static args = {
    prompt: Args.string({ description: 'The prompt to send', required: true }),
  }

  static flags = {
    model: Flags.string({ description: 'Model or Byte alias (default: auto, routes to your enabled model)', default: 'auto' }),
    'max-tokens': Flags.integer({ description: 'Maximum output tokens' }),
    tools: Flags.string({
      description: 'JSON array of OpenAI-style tool definitions to offer the model (enables agentic tool calling).',
    }),
    'tool-choice': Flags.string({
      description: 'How the model may use the tools: "auto", "none", "required", or a JSON object selecting one tool. Requires --tools.',
    }),
    stream: Flags.boolean({ description: 'Stream the response (and any tool-call deltas) as Server-Sent Events.' }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(Run)
    const key = this.requireByteKey(flags)

    const body: Record<string, unknown> = { model: flags.model, messages: [{ role: 'user', content: args.prompt }] }
    if (flags['max-tokens'] !== undefined) body.max_tokens = flags['max-tokens']

    // --tools is a JSON array; --tool-choice is a bare string (auto/none/required) or a JSON
    // object. Parse both up front so a malformed value is a clean usage error, not a 400.
    if (flags.tools !== undefined) body.tools = parseTools(flags.tools)
    if (flags['tool-choice'] !== undefined) {
      if (flags.tools === undefined) {
        return this.error('--tool-choice requires --tools.', { code: 'BYTE_USAGE', exit: 2 })
      }
      body.tool_choice = parseToolChoice(flags['tool-choice'])
    }

    if (flags.stream) {
      body.stream = true
      return this.runStream(flags, key, body)
    }
    return this.runOnce(flags, key, body)
  }

  // Non-streaming path: one POST, print the message content + any tool calls, then a usage
  // footer and a truncation warning (1.pdf #9) when the gateway capped the output.
  private async runOnce(flags: Record<string, any>, key: string, body: Record<string, unknown>): Promise<unknown> {
    const res: any = await this.api(flags).chat(key, body)
    if (this.jsonEnabled()) return res

    const message = res.choices?.[0]?.message ?? {}
    const content = message.content ?? ''
    if (content) this.log(content)
    const toolCalls = Array.isArray(message.tool_calls) ? message.tool_calls : []
    if (toolCalls.length) this.printToolCalls(toolCalls.map((tc: any) => ({ name: tc?.function?.name ?? tc?.name ?? '', args: tc?.function?.arguments ?? '' })))

    const finishReason = res.choices?.[0]?.finish_reason
    const usage = res.usage ?? {}
    this.log('')
    this.log(`- ${usage.prompt_tokens ?? 0} in / ${usage.completion_tokens ?? 0} out tokens · model ${res.model ?? flags.model}`)
    this.warnIfTruncated(usage, finishReason)
    return res
  }

  // Streaming path: accumulate content deltas (printed as they arrive) and tool-call deltas
  // (reassembled and printed at the end), then the same truncation warning off the terminal
  // finish_reason / usage.byte_truncated the gateway attaches to its final chunk.
  private async runStream(flags: Record<string, any>, key: string, body: Record<string, unknown>): Promise<unknown> {
    const api = this.api(flags) as unknown as { streamChat(byteKey: string, b: Record<string, unknown>): AsyncGenerator<any> }
    const chunks: any[] = []
    let content = ''
    let usage: any = {}
    const json = this.jsonEnabled()

    for await (const chunk of api.streamChat(key, body)) {
      chunks.push(chunk)
      if (chunk?.usage) usage = chunk.usage
      const delta = chunk?.choices?.[0]?.delta ?? {}
      if (typeof delta.content === 'string' && delta.content) {
        content += delta.content
        if (!json) process.stdout.write(delta.content)
      }
    }

    const toolCalls = accumulateToolCalls(chunks)
    const finishReason = terminalFinishReason(chunks)
    // BV-024: surface the RESOLVED model alias, not the request's "auto". The gateway carries
    // the routed model on the stream (per-chunk model / a resolved-model hint on the final
    // usage); resolveStreamModel digs it out and only falls back to what the user asked for
    // when the stream genuinely surfaced nothing more specific.
    const model = resolveStreamModel(chunks, usage, String(flags.model))

    if (json) {
      return { model, content, tool_calls: toolCalls, finish_reason: finishReason, usage }
    }

    if (content && !content.endsWith('\n')) this.log('')
    if (toolCalls.length) this.printToolCalls(toolCalls.map((tc) => ({ name: tc.name, args: tc.args })))
    this.log('')
    this.log(`- ${usage.prompt_tokens ?? 0} in / ${usage.completion_tokens ?? 0} out tokens · model ${model}`)
    this.warnIfTruncated(usage, finishReason)
    return { model, content, tool_calls: toolCalls, finish_reason: finishReason, usage }
  }

  private printToolCalls(calls: Array<{ name: string; args: string }>): void {
    this.log('')
    this.log('Tool calls:')
    for (const c of calls) this.log(`  ${c.name || '(unnamed)'}(${(c.args ?? '').trim() || '{}'})`)
  }

  // 1.pdf #9: tell the user when the answer was cut short. The gateway sets usage.byte_truncated
  // when it clamped the output; OpenAI-style finish_reason "length" means the model hit the cap.
  private warnIfTruncated(usage: any, finishReason: unknown): void {
    if (this.jsonEnabled()) return
    const byteTruncated = Boolean(usage?.byte_truncated)
    const hitLength = finishReason === 'length'
    if (byteTruncated || hitLength) {
      this.warn('Output was truncated (the response hit the model/Byte output-token cap). Re-run with a higher --max-tokens, or a model with a larger output cap, for the full answer.')
    }
  }
}

// Resolve the model alias to report for a streamed run (BV-024). A `run --model auto` that the
// router resolves to e.g. byte-2-deepseek-v4-flash must report the RESOLVED alias in --json, not
// the literal "auto" the user typed (OpenAI clients key off the real model name). The gateway
// surfaces the resolved model in one of a few shapes depending on backend version, so we look,
// in priority order, at: an explicit resolved-model hint on the final usage block; any chunk's
// `model` field that is more specific than what was requested; then fall back to the requested
// value. The `requested` fallback guarantees we never return empty/undefined.
export function resolveStreamModel(chunks: any[], usage: any, requested: string): string {
  const RESOLVED_KEYS = ['byte_resolved_model', 'resolved_model', 'routed_model', 'selected_alias', 'byte_model']
  const pick = (obj: any): string | undefined => {
    if (!obj || typeof obj !== 'object') return undefined
    for (const k of RESOLVED_KEYS) {
      const v = obj[k]
      if (typeof v === 'string' && v.trim()) return v.trim()
    }
    return undefined
  }

  // 1) An explicit resolved-model hint wins wherever it appears (final usage or any chunk).
  const fromUsage = pick(usage)
  if (fromUsage) return fromUsage
  for (let i = chunks.length - 1; i >= 0; i--) {
    const hint = pick(chunks[i]) ?? pick(chunks[i]?.usage)
    if (hint) return hint
  }

  // 2) Otherwise, the most specific chunk.model: prefer the last chunk whose model differs from
  //    the requested value (a router that echoed the resolved alias), else any non-empty model.
  let anyModel: string | undefined
  for (let i = chunks.length - 1; i >= 0; i--) {
    const m = chunks[i]?.model
    if (typeof m === 'string' && m.trim()) {
      if (m.trim() !== requested) return m.trim()
      anyModel = anyModel ?? m.trim()
    }
  }
  return anyModel ?? requested
}

// Parse --tools into an array of tool definition objects. Throws a clean usage ByteError on
// malformed JSON or a non-array so the user gets an actionable message, not a gateway 400.
export function parseTools(raw: string): unknown[] {
  let parsed: unknown
  try {
    parsed = JSON.parse(raw)
  } catch {
    throw new ByteError('--tools must be a JSON array of tool definitions (it did not parse as JSON).', 'BYTE_USAGE', 2)
  }
  if (!Array.isArray(parsed)) {
    throw new ByteError('--tools must be a JSON ARRAY of tool definitions.', 'BYTE_USAGE', 2)
  }
  return parsed
}

// Parse --tool-choice: a bare keyword (auto/none/required) passes through as a string; a JSON
// object (selecting a specific function) is parsed; anything else is a usage error.
export function parseToolChoice(raw: string): unknown {
  const trimmed = raw.trim()
  if (trimmed === 'auto' || trimmed === 'none' || trimmed === 'required') return trimmed
  if (trimmed.startsWith('{')) {
    try {
      return JSON.parse(trimmed)
    } catch {
      throw new ByteError('--tool-choice looked like JSON but did not parse. Use "auto", "none", "required", or a valid JSON object.', 'BYTE_USAGE', 2)
    }
  }
  throw new ByteError('--tool-choice must be "auto", "none", "required", or a JSON object selecting one tool.', 'BYTE_USAGE', 2)
}
