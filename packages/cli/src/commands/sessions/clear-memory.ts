import { Args, Flags } from '@oclif/core'
import { randomUUID } from 'node:crypto'

import { BaseCommand } from '../../base'

export default class SessionsClearMemory extends BaseCommand {
  static description = "Clear Byte's stored conversation memory (cross-request context) for a session, or for all sessions."

  static examples = [
    '<%= config.bin %> sessions clear-memory --all',
    '<%= config.bin %> sessions clear-memory sess_abc123',
  ]

  static args = {
    session: Args.string({ description: 'Session id to clear (omit and use --all to clear every session)', required: false }),
  }

  static flags = {
    all: Flags.boolean({ description: 'Clear memory for every session in the org' }),
    yes: Flags.boolean({ char: 'y', description: 'Skip the confirmation prompt (only the --all path prompts)' }),
    force: Flags.boolean({ char: 'f', description: 'Alias for --yes' }),
    'idempotency-key': Flags.string({
      description: 'Idempotency key so a retried clear is a no-op the second time (auto-generated if omitted)',
    }),
  }

  async run(): Promise<unknown> {
    const { args, flags } = await this.parse(SessionsClearMemory)
    await this.requireToken(flags)
    if (!args.session && !flags.all) {
      return this.error('Pass a session id or --all.', { exit: 2 })
    }

    // Clearing memory for a single session is scoped and expected, so it does not prompt.
    // `--all` wipes cross-request context for the WHOLE org, so confirm that blast radius.
    // Machines (--json / non-TTY) and an explicit --yes/--force skip the prompt.
    if (flags.all) {
      const ok = await this.confirmDestructive('Clear conversation memory for EVERY session in the org? This cannot be undone.', flags)
      if (!ok) {
        if (!this.jsonEnabled()) this.log('Aborted. No changes made.')
        return { status: 'aborted' }
      }
    }

    const body: Record<string, unknown> = {}
    if (args.session) body.session_id = args.session
    if (flags.all) body.all = true
    const idempotencyKey = flags['idempotency-key'] || randomUUID()

    // api.ts (Agent A) does not expose a dedicated clearSessionMemory() yet, so call the
    // control-plane route through the public request(); forward the idempotency key as a
    // header so a retried clear is safe. Swap to api.clearSessionMemory(...) once it lands.
    const res = await this.api(flags).request('POST', '/api/v1/session-memory/clear', {
      body,
      idempotencyKeyValue: idempotencyKey,
    } as any)

    if (this.jsonEnabled()) return res
    const scope = flags.all ? 'all sessions' : `session ${args.session}`
    // The backend returns {"deleted": {"session_memory": n}}; read the count from there.
    const cleared = (res as any)?.deleted?.session_memory
    this.log(`Cleared conversation memory for ${scope}${typeof cleared === 'number' ? ` (${cleared} record(s))` : ''}.`)
    return res
  }
}
