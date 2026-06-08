import { Command, Flags } from '@oclif/core'

import { ByteApi } from './lib/api'
import { DEFAULT_BASE_URL, getProfile, profileName } from './lib/config'
import { getByteKey, getToken, getTokenExpiry } from './lib/credentials'
import { ByteError } from './lib/errors'
import { friendlyError, renderErrorPanel } from './lib/friendly'

// Within this window before a token expires, commands print a one-line nudge to renew.
// It is advisory only: the command still runs with the current (still-valid) token.
const RENEW_WINDOW_MS = 3 * 24 * 60 * 60 * 1000

export abstract class BaseCommand extends Command {
  static enableJsonFlag = true

  static baseFlags = {
    profile: Flags.string({ description: 'Configuration profile to use', env: 'BYTE_PROFILE' }),
    'base-url': Flags.string({ description: 'Override the API base URL', env: 'BYTE_BASE_URL' }),
    'timeout-ms': Flags.integer({ description: 'Per-request timeout in milliseconds', env: 'BYTE_TIMEOUT_MS', default: 30000 }),
    'max-retries': Flags.integer({ description: 'Max attempts for retry-safe requests', env: 'BYTE_MAX_RETRIES', default: 3 }),
    'no-retry': Flags.boolean({ description: 'Disable automatic retries (one attempt per request)', default: false }),
  }

  protected profileFrom(flags: Record<string, any>): string {
    return profileName(flags.profile)
  }

  protected baseUrlFrom(flags: Record<string, any>): string {
    return flags['base-url'] || getProfile(this.profileFrom(flags)).base_url || DEFAULT_BASE_URL
  }

  // Resolve the resilience knobs from flags/env. --no-retry caps attempts at 1, which is
  // exactly today's behavior (a single try, no backoff): the never-worse default path.
  protected apiOptions(flags: Record<string, any>): { timeoutMs?: number; maxRetries?: number } {
    const timeoutMs = typeof flags['timeout-ms'] === 'number' ? flags['timeout-ms'] : undefined
    const maxRetries = flags['no-retry'] ? 1 : typeof flags['max-retries'] === 'number' ? flags['max-retries'] : undefined
    return { timeoutMs, maxRetries }
  }

  protected api(flags: Record<string, any>, opts: { auth?: boolean } = {}): ByteApi {
    const token = opts.auth === false ? undefined : getToken(this.profileFrom(flags))
    return new ByteApi(this.baseUrlFrom(flags), token, this.apiOptions(flags))
  }

  protected requireToken(flags: Record<string, any>): string {
    const profile = this.profileFrom(flags)
    const stored = getToken(profile)
    if (!stored) {
      throw new ByteError('Not signed in. Run `bytevion login` first.', 'BYTE_AUTH_REQUIRED', 3)
    }
    this.nudgeIfExpiringSoon(profile)
    return stored
  }

  // Advisory expiry nudge. Only warns (to stderr, and never under --json); it never blocks
  // or alters the command, so behavior is unchanged for anyone who ignores it.
  private nudgeIfExpiringSoon(profile: string): void {
    if (this.jsonEnabled()) return
    const expiry = getTokenExpiry(profile)
    if (expiry === undefined) return
    const remaining = expiry - Date.now()
    if (remaining > 0 && remaining <= RENEW_WINDOW_MS) {
      const days = Math.max(1, Math.ceil(remaining / (24 * 60 * 60 * 1000)))
      this.logToStderr(`Your Byte session expires in ${days} day(s). Renew with \`bytevion login --renew\`.`)
    }
  }

  protected requireByteKey(flags: Record<string, any>): string {
    const key = getByteKey(this.profileFrom(flags))
    if (!key) {
      throw new ByteError('No Byte API key for this profile. Run `bytevion init` or `bytevion keys create`.', 'BYTE_KEY_REQUIRED', 4)
    }
    return key
  }

  protected optionalByteKey(flags: Record<string, any>): string | undefined {
    return getByteKey(this.profileFrom(flags))
  }

  protected async catch(err: Error & { exitCode?: number }): Promise<unknown> {
    if (err instanceof ByteError) {
      // --json callers want the machine-readable oclif error; humans get a panel that
      // says what broke, why, and the exact next command — then we exit with the code.
      if (this.jsonEnabled()) {
        return this.error(err.message, { code: err.code, exit: err.exit })
      }
      this.logToStderr(renderErrorPanel(friendlyError(err), err.code, err.requestId))
      return this.exit(err.exit)
    }
    return super.catch(err)
  }
}
