import { Command, Flags } from '@oclif/core'

import { ByteApi } from './lib/api'
import { silentRefresh } from './lib/auth'
import { DEFAULT_BASE_URL, getProfile, profileName } from './lib/config'
import { byteKeyMismatch, getByteKey, getToken, getTokenExpiry } from './lib/credentials'
import { ByteError } from './lib/errors'
import { friendlyError, renderErrorPanel } from './lib/friendly'
import { renderTable } from './lib/output'
import { interactive } from './lib/tty'
import * as ui from './lib/ui'

// Within this window before a token expires, commands print a one-line nudge to renew.
// It is advisory only: the command still runs with the current (still-valid) token.
const RENEW_WINDOW_MS = 3 * 24 * 60 * 60 * 1000

// Node's setTimeout/AbortSignal.timeout reject anything above the 32-bit signed max; a value
// past it silently clamps to 1ms and leaks a TimeoutOverflowWarning (BV-051). Bound the flag
// here so the user always gets the timeout they asked for (or a clean usage error), never the
// opposite (a 1ms timeout) plus Node noise on stderr.
const MAX_TIMEOUT_MS = 2_147_483_647

// A host is allowed to receive the control token over http only when it is loopback (local
// dev). Anything else must be https so the bearer token never crosses the wire in cleartext.
function isLoopbackHost(host: string): boolean {
  const h = host.toLowerCase()
  return h === 'localhost' || h === '127.0.0.1' || h === '::1' || h === '[::1]' || h.endsWith('.localhost')
}

// Normalize + validate a base URL (BV-005 / BV-015 / BV-052). Strips trailing slashes at the
// SOURCE so no downstream writer can emit `host//v1`, requires a parseable absolute URL, and
// enforces https for any non-loopback host (http is allowed only for localhost/127.0.0.1).
// Throws a usage-class ByteError (exit 2) on a malformed or insecure URL so a typo is reported
// as the local misconfiguration it is, never as an offline/network failure. Exported for tests.
export function normalizeBaseUrl(raw: string): string {
  const trimmed = (raw || '').trim()
  let url: URL
  try {
    url = new URL(trimmed)
  } catch {
    throw new ByteError(
      `Invalid --base-url "${raw}". Use a full URL like https://admin.bytevion.com.`,
      'BYTE_USAGE',
      2,
    )
  }
  if (url.protocol !== 'https:' && url.protocol !== 'http:') {
    throw new ByteError(`Unsupported scheme in --base-url "${raw}". Use https://.`, 'BYTE_USAGE', 2)
  }
  if (url.protocol === 'http:' && !isLoopbackHost(url.hostname)) {
    throw new ByteError(
      `Refusing to use an insecure http base URL for "${url.host}". Use https:// (http:// is allowed only for localhost).`,
      'BYTE_USAGE',
      2,
    )
  }
  // Re-serialize from the parsed URL and strip any trailing slash(es) so the stored/forwarded
  // form is canonical (no `host//v1`). url.href always has a trailing slash for an origin-only
  // URL, which we strip too; a path keeps its segments minus a trailing slash.
  return url.href.replace(/\/+$/, '')
}

// The host (host:port) of a base URL, lowercased, or '' if unparseable. Used to compare the
// resolved host against the trusted set before sending the control token (BV-005).
function hostOf(baseUrl: string): string {
  try {
    return new URL(baseUrl).host.toLowerCase()
  } catch {
    return ''
  }
}

export abstract class BaseCommand extends Command {
  static enableJsonFlag = true

  static baseFlags = {
    profile: Flags.string({ description: 'Configuration profile to use', env: 'BYTE_PROFILE' }),
    'base-url': Flags.string({ description: 'Override the API base URL', env: 'BYTE_BASE_URL' }),
    // min/max are enforced by oclif at parse time: a value <= 0 or past the 32-bit signed max
    // is a clean usage error (exit 2), never a silently-clamped 1ms timeout + an overflow
    // warning on stderr (BV-051), and never a negative value reaching AbortSignal (BV-052).
    'timeout-ms': Flags.integer({
      description: 'Per-request timeout in milliseconds',
      env: 'BYTE_TIMEOUT_MS',
      default: 30000,
      min: 1,
      max: MAX_TIMEOUT_MS,
    }),
    'max-retries': Flags.integer({ description: 'Max attempts for retry-safe requests', env: 'BYTE_MAX_RETRIES', default: 3, min: 1 }),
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
    const raw = flags['base-url'] || getProfile(this.profileFrom(flags)).base_url || DEFAULT_BASE_URL
    return normalizeBaseUrl(raw)
  }

  // Record the resolved profile/base URL for a later silent refresh on a 401.
  private rememberAuthContext(flags: Record<string, any>): void {
    this.authContext = { profile: this.profileFrom(flags), baseUrl: this.baseUrlFrom(flags) }
  }

  // Resolve the resilience knobs from flags/env. --no-retry caps attempts at 1, which is
  // exactly today's behavior (a single try, no backoff): the never-worse default path. The
  // timeout is clamped to a sane positive range as a final guard so no out-of-range value ever
  // reaches AbortSignal.timeout (BV-051/BV-052), even if a flag arrives unvalidated.
  protected apiOptions(flags: Record<string, any>): { timeoutMs?: number; maxRetries?: number } {
    let timeoutMs: number | undefined
    if (typeof flags['timeout-ms'] === 'number' && Number.isFinite(flags['timeout-ms'])) {
      timeoutMs = Math.min(MAX_TIMEOUT_MS, Math.max(1, Math.floor(flags['timeout-ms'])))
    }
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
    // BV-005: before the control token can leave this machine (the silent refresh below sends
    // it too), make sure the resolved host is one we trust. A mistyped/injected --base-url that
    // points the existing session token at a rogue host is a token-exfiltration vector.
    await this.assertTokenHostTrusted(flags, profile)
    const refreshed = await this.maybeRenewInWindow(flags, profile)
    if (refreshed) return refreshed
    this.nudgeIfExpiringSoon(profile)
    return stored
  }

  // Guard the PERSISTED control (Bearer) token against being redirected to an unexpected host
  // (BV-005). The threat is narrow: a real login session stored on disk for host A, then a
  // mistyped/injected --base-url/BYTE_BASE_URL pointing that session token at host B. So the
  // guard fires ONLY when (a) the token came from persisted storage (NOT an env-supplied
  // BYTE_TOKEN, which is deliberate scripted auth the user chose for whatever base they set),
  // and (b) the resolved host is neither the built-in default nor the host this profile logged
  // in to. When it fires, the user must explicitly opt in: interactively via a confirm, or
  // non-interactively/--json via --yes/--force or BYTE_ALLOW_HOST matching the target host.
  // Never blocks a no-token call, a gateway (byte-key) call, or env-token scripted usage.
  private async assertTokenHostTrusted(flags: Record<string, any>, profile: string): Promise<void> {
    // An env-supplied token is the caller deliberately scripting auth against their chosen
    // base URL; there is no persisted session to exfiltrate, so do not interfere.
    if (process.env.BYTE_TOKEN) return

    const target = hostOf(this.baseUrlFrom(flags))
    const defaultHost = hostOf(DEFAULT_BASE_URL)
    const profileHost = hostOf(getProfile(profile).base_url || DEFAULT_BASE_URL)
    if (!target || target === defaultHost || target === profileHost) return

    // An explicit allow: env var naming the host, or a confirmation flag, opts in without a prompt.
    const allowEnv = (process.env.BYTE_ALLOW_HOST || '').toLowerCase().trim()
    if (allowEnv && allowEnv === target) return
    if (flags?.yes || flags?.force) return

    const detail = `Refusing to send your Byte session token to "${target}" (not your default or signed-in host).`
    if (!interactive()) {
      // Machines must not silently leak the token to an unexpected host. Refuse with a clear,
      // actionable usage error instead of auto-proceeding.
      throw new ByteError(
        `${detail} Re-run with --yes, set BYTE_ALLOW_HOST=${target}, or \`bytevion login\` to that host first.`,
        'BYTE_UNTRUSTED_HOST',
        2,
      )
    }
    const ok = await ui.confirm({ message: `${detail} Send it anyway?`, initialValue: false })
    if (!ok) {
      throw new ByteError(`${detail} Aborted.`, 'BYTE_UNTRUSTED_HOST', 2)
    }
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

  // Wiring flows (integrate/connect/sync) write configs that outlive this shell, so the
  // signed-in profile key wins over a divergent BYTE_API_KEY env value; runtime commands
  // keep env-first semantics for CI overrides.
  protected wiringByteKey(flags: Record<string, any>): string {
    const mismatch = byteKeyMismatch(this.profileFrom(flags))
    if (mismatch) {
      this.logToStderr('BYTE_API_KEY in this shell differs from your signed-in profile key; wiring with the profile key. Run `bytevion sync` to refresh shell env blocks, or unset BYTE_API_KEY.')
      return mismatch.stored
    }
    return this.requireByteKey(flags)
  }

  protected optionalByteKey(flags: Record<string, any>): string | undefined {
    return getByteKey(this.profileFrom(flags))
  }

  // The shared tail of every list command (providers/keys/batch/mcp/sessions): --json returns
  // the raw rows untouched; an empty list logs the supplied guidance line; otherwise the rows
  // map through `row` into one renderTable call, and an optional `after` hook prints the
  // footer (counts/notes) ONLY on the table path — exactly the behavior each command had
  // inline. Always resolves to the rows so `run()` can `return this.runList(...)` directly.
  protected async runList<T>(
    rows: T[],
    opts: {
      empty: string
      head: string[]
      row: (item: T) => Array<string | number | null | undefined>
      after?: () => Promise<void>
    },
  ): Promise<T[]> {
    if (this.jsonEnabled()) return rows
    if (!rows.length) {
      this.log(opts.empty)
      return rows
    }
    this.log(renderTable(opts.head, rows.map((item) => opts.row(item))))
    await opts.after?.()
    return rows
  }

  // Confirm a destructive action before it runs. Returns true to proceed, false to abort.
  //
  // BV-008: a non-interactive or --json invocation must NOT silently auto-proceed. The old
  // behavior treated "no TTY" as implicit consent, so a scripted typo (`config reset --json`,
  // `logout --all` in CI, `sessions clear-memory --all` in a pipe) wiped config / revoked every
  // session / cleared org memory with no opt-in. Now consent in a non-interactive context is
  // EXPLICIT only: --yes or --force. Without it we refuse (return false) rather than prompt
  // (which would deadlock on a closed stdin) or proceed (which would be the data-loss bug).
  // An explicit --yes/--force always proceeds. A real interactive human is still asked; a
  // closed-stdin/CI caller without --yes is safely declined.
  protected async confirmDestructive(message: string, flags: Record<string, any>): Promise<boolean> {
    if (flags?.yes || flags?.force) return true
    if (this.jsonEnabled() || !interactive()) {
      // Tell a human watching stderr WHY nothing happened; machines branch on the false return
      // / the "aborted" payload the caller emits. Never printed under a successful --yes path.
      this.logToStderr('Refusing a destructive action without confirmation. Re-run with --yes (or --force) to proceed.')
      return false
    }
    return ui.confirm({ message, initialValue: false })
  }

  // Shape the --json error envelope (BV-003). oclif calls this from its catch() JSON path and
  // writes the result to STDOUT. For a ByteError we emit a stable, machine-parseable
  // {error:{code,message,status,requestId}} so `bytevion ... --json | jq` works on EVERY error
  // path (auth/4xx/5xx), not just the success path. Non-ByteErrors keep oclif's default shape.
  protected toErrorJson(err: unknown): unknown {
    if (err instanceof ByteError) {
      return {
        error: {
          code: err.code,
          message: err.message,
          status: err.status ?? null,
          requestId: err.requestId ?? null,
        },
      }
    }
    return super.toErrorJson(err)
  }

  protected async catch(err: Error & { exitCode?: number }): Promise<unknown> {
    if (err instanceof ByteError) {
      // A 401/403 means the stored token was rejected (expired/rotated). Attempt one silent
      // refresh so the user's NEXT command succeeds without a manual re-login; the current
      // command still surfaces its error (its body already ran on the stale token and cannot
      // be safely replayed from here). The refresh runs under --json too; only the human
      // "session renewed, retry" nudge is JSON-gated.
      if (this.isAuthRejection(err)) await this.recoverFromAuthRejection()

      // BV-003: under --json we must NOT throw a human CLIError (the old `this.error(...)` did,
      // which left stdout empty and printed human text to stderr). Instead emit the JSON error
      // envelope to STDOUT via oclif's JSON path and set the exit code, WITHOUT throwing,
      // exactly mirroring the --json success path so a consumer can always parse stdout.
      if (this.jsonEnabled()) {
        process.exitCode = err.exit
        this.logJson(this.toErrorJson(err))
        return
      }
      this.logToStderr(renderErrorPanel(friendlyError(err), err.code, err.requestId))
      if (this.isAuthRejection(err)) {
        // The recovery above ran a refresh fetch whose libuv handles can still be closing;
        // a forced exit at that moment aborts the process with a native assertion on Windows
        // instead of the documented code. Set the exit code and let the loop drain naturally,
        // exactly like the --json branch (which has always exited cleanly this way).
        process.exitCode = err.exit
        return
      }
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
