import { Command, Flags } from '@oclif/core'

import { ByteApi } from './lib/api'
import { silentRefresh } from './lib/auth'
import { DEFAULT_BASE_URL, getProfile, profileName } from './lib/config'
import { getByteKey, getToken, getTokenExpiry } from './lib/credentials'
import { ByteError } from './lib/errors'
import { friendlyError, renderErrorPanel } from './lib/friendly'
import { interactive } from './lib/tty'
import * as ui from './lib/ui'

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

  // Re-entry guard so a single command never fires more than one silent refresh, whether the
  // trigger is the proactive renew-window check or a 401 surfacing through catch().
  private refreshAttempted = false

  // The profile + base URL the command resolved for its API calls, captured so the 401 recovery
  // in catch() refreshes the RIGHT profile even with an explicit --profile/--base-url (oclif does
  // not expose parsed flags on the instance). Set by api() and requireToken(); read by catch().
  private authContext?: { profile: string; baseUrl: string }

  protected profileFrom(flags: Record<string, any>): string {
    return profileName(flags.profile)
  }

  protected baseUrlFrom(flags: Record<string, any>): string {
    return flags['base-url'] || getProfile(this.profileFrom(flags)).base_url || DEFAULT_BASE_URL
  }

  // Record the resolved profile/base URL for a later silent refresh on a 401.
  private rememberAuthContext(flags: Record<string, any>): void {
    this.authContext = { profile: this.profileFrom(flags), baseUrl: this.baseUrlFrom(flags) }
  }

  // Resolve the resilience knobs from flags/env. --no-retry caps attempts at 1, which is
  // exactly today's behavior (a single try, no backoff): the never-worse default path.
  protected apiOptions(flags: Record<string, any>): { timeoutMs?: number; maxRetries?: number } {
    const timeoutMs = typeof flags['timeout-ms'] === 'number' ? flags['timeout-ms'] : undefined
    const maxRetries = flags['no-retry'] ? 1 : typeof flags['max-retries'] === 'number' ? flags['max-retries'] : undefined
    return { timeoutMs, maxRetries }
  }

  protected api(flags: Record<string, any>, opts: { auth?: boolean } = {}): ByteApi {
    this.rememberAuthContext(flags)
    const token = opts.auth === false ? undefined : getToken(this.profileFrom(flags))
    return new ByteApi(this.baseUrlFrom(flags), token, this.apiOptions(flags))
  }

  // Require a signed-in token. Throws BYTE_AUTH_REQUIRED (synchronously, before any await) when
  // no token is stored. When a token IS present and sits inside the renew window, transparently
  // exchange it for a fresh one in place so the command runs on a long-lived token and the user
  // never hits an expiry mid-session. The refresh is best-effort: any failure falls through to
  // the still-valid current token (never-worse), and a one-line human nudge is printed unless
  // the renew succeeded or --json is set. Returns the token the command should use.
  protected async requireToken(flags: Record<string, any>): Promise<string> {
    this.rememberAuthContext(flags)
    const profile = this.profileFrom(flags)
    const stored = getToken(profile)
    if (!stored) {
      throw new ByteError('Not signed in. Run `bytevion login` first.', 'BYTE_AUTH_REQUIRED', 3)
    }
    const refreshed = await this.maybeRenewInWindow(flags, profile)
    if (refreshed) return refreshed
    this.nudgeIfExpiringSoon(profile)
    return stored
  }

  // Proactive renew: when the stored token is inside the renew window, attempt exactly one
  // silent cliRefresh()+setToken. Returns the new token on success, undefined otherwise (no
  // expiry tracked, outside the window, or the refresh failed). Honored under --json too; only
  // the visible nudge in nudgeIfExpiringSoon stays JSON-gated.
  private async maybeRenewInWindow(flags: Record<string, any>, profile: string): Promise<string | undefined> {
    const expiry = getTokenExpiry(profile)
    if (expiry === undefined) return undefined
    const remaining = expiry - Date.now()
    if (remaining <= 0 || remaining > RENEW_WINDOW_MS) return undefined
    return this.attemptSilentRefresh(profile, this.baseUrlFrom(flags))
  }

  // One-shot silent token refresh shared by the proactive path and the 401 recovery in catch().
  // Never throws: a failed refresh resolves to undefined so the caller keeps the current token
  // (or surfaces the original error). The re-entry guard makes a second call within the same
  // command a no-op.
  private async attemptSilentRefresh(profile: string, baseUrl: string): Promise<string | undefined> {
    if (this.refreshAttempted) return undefined
    this.refreshAttempted = true
    try {
      return await silentRefresh({ baseUrl, profile })
    } catch {
      return undefined
    }
  }

  // Advisory expiry nudge. Only warns (to stderr, and never under --json); it never blocks
  // or alters the command, so behavior is unchanged for anyone who ignores it. Skipped once a
  // silent refresh has already extended the session this run.
  private nudgeIfExpiringSoon(profile: string): void {
    if (this.jsonEnabled() || this.refreshAttempted) return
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

  // Confirm a destructive action before it runs. Returns true to proceed, false to abort.
  // Machines and explicit opt-ins never see a prompt: --yes / --force / --json and any
  // non-interactive context (pipe, CI, BYTE_NO_MENU) auto-proceed so a destructive command is
  // never able to deadlock a non-TTY caller waiting on stdin. Only a real, interactive,
  // human-driven invocation is asked; declining there aborts without side effects.
  protected async confirmDestructive(message: string, flags: Record<string, any>): Promise<boolean> {
    if (flags?.yes || flags?.force || this.jsonEnabled() || !interactive()) return true
    return ui.confirm({ message, initialValue: false })
  }

  protected async catch(err: Error & { exitCode?: number }): Promise<unknown> {
    if (err instanceof ByteError) {
      // A 401/403 means the stored token was rejected (expired/rotated). Attempt one silent
      // refresh so the user's NEXT command succeeds without a manual re-login; the current
      // command still surfaces its error (its body already ran on the stale token and cannot
      // be safely replayed from here). The refresh runs under --json too; only the human
      // "session renewed, retry" nudge is JSON-gated.
      if (this.isAuthRejection(err)) await this.recoverFromAuthRejection()

      // --json callers want the machine-readable oclif error; humans get a panel that
      // says what broke, why, and the exact next command, then we exit with the code.
      if (this.jsonEnabled()) {
        return this.error(err.message, { code: err.code, exit: err.exit })
      }
      this.logToStderr(renderErrorPanel(friendlyError(err), err.code, err.requestId))
      return this.exit(err.exit)
    }
    return super.catch(err)
  }

  // True when an error is the server rejecting our credentials (HTTP 401/403 or the auth
  // exit code), as opposed to a not-configured/usage error.
  private isAuthRejection(err: ByteError): boolean {
    return err.status === 401 || err.status === 403
  }

  // Best-effort silent refresh on a credential rejection. Uses the profile/base URL the command
  // already resolved for its API calls (captured in authContext by api()/requireToken()), so an
  // explicit --profile/--base-url is honored. Falls back to default resolution if no API call
  // ran first. Never throws; the human "session renewed, retry" nudge stays JSON-gated.
  private async recoverFromAuthRejection(): Promise<void> {
    const ctx = this.authContext ?? { profile: this.profileFrom({}), baseUrl: this.baseUrlFrom({}) }
    const renewed = await this.attemptSilentRefresh(ctx.profile, ctx.baseUrl)
    if (renewed && !this.jsonEnabled()) {
      this.logToStderr('Your Byte session was renewed. Re-run the command to continue.')
    }
  }
}
