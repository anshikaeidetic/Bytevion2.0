import { STATUS_CODES } from 'node:http'

import pc from 'picocolors'

import { ByteError } from './errors'

export interface Friendly {
  issue: string
  why: string
  next: string
}

// The set of bare HTTP reason phrases ("Unprocessable Entity", "Bad Request", ...) lowercased.
// byteErrorFromResponse falls back to the HTTP statusText when a body carries no usable
// message, so a reason that is ONLY a status phrase is not a real server explanation and must
// never be surfaced to the user as one; that is the exact leak BV-058 flags.
const HTTP_REASON_PHRASES = new Set(
  Object.values(STATUS_CODES)
    .filter((v): v is string => typeof v === 'string')
    .map((v) => v.toLowerCase()),
)

function isBareStatusText(reason: string): boolean {
  const r = reason.trim().toLowerCase()
  return r === '' || r === 'request failed' || HTTP_REASON_PHRASES.has(r)
}

// Translates a ByteError (HTTP status + BYTE_* / provider detail code) into plain
// language a first-time user can act on: what happened, why, and the exact next
// command. The goal is that no error ever leaves someone stuck.
export function friendlyError(err: ByteError): Friendly {
  const code = (err.code || '').toUpperCase()
  const status = err.status
  // The gateway puts the real upstream reason in the message as "CODE: reason".
  // Strip the leading code so we can fold the reason into the explanation.
  const reason = (err.message || '').replace(new RegExp(`^${code}:\\s*`, 'i'), '').trim()
  const withReason = (base: string): string => (reason && reason !== code ? `${base} (${reason})` : base)

  const byCode: Record<string, Friendly> = {
    BYTE_AUTH_REQUIRED: {
      issue: 'You are not signed in yet.',
      why: 'This command needs your Byte account.',
      next: 'bytevion login',
    },
    BYTE_KEY_REQUIRED: {
      issue: 'This profile has no Byte API key.',
      why: 'Requests run through a Byte key so every optimization applies automatically.',
      next: 'bytevion keys create',
    },
    BYTE_API_OFFLINE: {
      issue: 'Could not reach the Byte service.',
      why: 'You may be offline, or the base URL is pointed somewhere unexpected.',
      next: 'bytevion doctor',
    },
    BYTE_API_TIMEOUT: {
      issue: 'The request to Byte timed out.',
      why: 'The service did not answer within the time limit. It may be slow, or the network is unreliable.',
      next: 'retry, or raise the limit with --timeout-ms (e.g. --timeout-ms 60000)',
    },
    BYTE_MODEL_FETCH_FAILED: {
      issue: 'Your provider was saved, but its model list could not be loaded.',
      why: 'The provider URL or key looks unreachable right now — your connection is still saved.',
      next: 'bytevion providers test',
    },
    BYTE_AUTO_PAIR_INCOMPLETE: {
      issue: 'Compare needs a baseline↔Byte model pair.',
      why: 'No two priced models have comparison enabled yet, so there is nothing to compare against.',
      next: 'bytevion providers compare --all',
    },
    BYTE_MODEL_COMPARE_DISABLED: {
      issue: 'Comparison is turned off for this model.',
      why: 'A model must have comparison enabled to run the direct-vs-Byte lanes.',
      next: 'bytevion providers compare <alias>',
    },
    BYTE_DEVICE_DENIED: {
      issue: 'Sign-in was declined in the browser.',
      why: 'The device approval was rejected or closed.',
      next: 'bytevion login',
    },
    BYTE_DEVICE_EXPIRED: {
      issue: 'The sign-in code expired.',
      why: 'It was not approved in time.',
      next: 'bytevion login',
    },
    BYTE_ALIAS_NOT_CONFIGURED: {
      issue: 'No model is wired to your Byte key yet.',
      why: 'A provider model has to be imported and enabled before the gateway can route to it.',
      next: 'bytevion setup   (or: bytevion providers add)',
    },
    BYTE_MODEL_KEY_REJECTED: {
      issue: withReason('Your provider rejected the request key.'),
      why: 'The upstream provider returned 401/403 — the saved provider API key is wrong, revoked, or out of scope.',
      next: 'bytevion providers rotate',
    },
    BYTE_MODEL_KEY_INVALID: {
      issue: 'The saved provider key could not be used.',
      why: 'It contains characters the provider will not accept, so the request never left Byte.',
      next: 'bytevion providers rotate',
    },
    BYTE_NATIVE_ROUTE_UNAVAILABLE: {
      issue: withReason('The provider does not recognize that model or route.'),
      why: 'The upstream returned 404 — the model name may be wrong for this provider, or the surface is not enabled.',
      next: 'bytevion providers test   (then check the model name)',
    },
    BYTE_NATIVE_RATE_LIMITED: {
      issue: withReason('The provider is rate-limiting your requests.'),
      why: 'The upstream returned 429 after Byte retried — too many requests, or the account quota is exhausted.',
      next: 'wait a few seconds and retry, or add a fallback provider (bytevion providers add)',
    },
    BYTE_NATIVE_BAD_REQUEST: {
      issue: withReason('The provider rejected the request as invalid.'),
      why: 'The upstream returned a 4xx — often the prompt exceeds the context window, or a parameter is unsupported for this model.',
      next: 'shorten the input or adjust --max-tokens, then retry',
    },
    BYTE_NATIVE_EMPTY_RESPONSE: {
      issue: 'The provider returned an empty answer.',
      why: 'The upstream completed but produced no content — sometimes a transient model hiccup.',
      next: 'retry; if it persists, try a different model',
    },
    BYTE_NATIVE_REQUEST_FAILED: {
      issue: withReason('The model provider hit an error finishing your request.'),
      why: 'The upstream returned a 5xx or an unreadable body. This is on the provider side, not your key.',
      next: 'retry shortly; if it persists, run `bytevion doctor` or add a fallback provider',
    },
    BYTE_NATIVE_UNAVAILABLE: {
      issue: 'The model provider is temporarily unreachable.',
      why: 'Byte could not connect, or paused calls after repeated failures (circuit breaker). It recovers on its own.',
      next: 'retry shortly; run `bytevion doctor` if it continues',
    },
  }
  if (byCode[code]) return byCode[code]

  if (status === 0) {
    return { issue: 'Could not reach the Byte service.', why: 'You may be offline.', next: 'bytevion doctor' }
  }
  if (status === 401) {
    return { issue: 'Your session or key was rejected.', why: 'It may have expired, been revoked, or be missing a scope.', next: 'bytevion login' }
  }
  if (status === 403) {
    return {
      issue: 'You do not have permission for that action.',
      why: 'Your role lacks the required scope — some commands (e.g. bill, certificate) need the billing or admin role.',
      next: 'Ask your workspace owner to grant the role, or run a command your role allows.',
    }
  }
  if (status === 404) {
    return {
      issue: 'That route or model was not found.',
      why: 'The model may not be wired to your key, or the surface (e.g. /v1/messages) is not enabled for it.',
      next: 'bytevion doctor',
    }
  }
  if (status === 429) {
    return { issue: 'Rate limit reached.', why: 'Too many requests landed in a short window.', next: 'wait a few seconds, then retry' }
  }
  if (status && status >= 500) {
    return {
      issue: 'The service hit an error finishing your request.',
      why: 'This is on the Byte side, not your input — your key and provider are fine.',
      next: 'bytevion doctor   (then retry shortly)',
    }
  }
  // The 4xx-validation bucket. A 400/422 means the SERVER rejected the request as malformed
  // or unprocessable (a bad id, an out-of-range parameter, an unsupported field). Without
  // this branch byteErrorFromResponse leaves the message as the raw HTTP statusText, so the
  // user sees a bare "Unprocessable Entity" / "Bad Request", exactly the unfriendly leak the
  // friendly layer exists to prevent. We fold the server's own reason in when it carries one
  // (and is not just the echoed code), otherwise give a plain, actionable line. A 422 on an
  // id-shaped command (explain/metrics) is in practice "no such record", which is why the
  // copy points at `bytevion requests` to find a valid id.
  if (status === 400 || status === 422) {
    const detail = reason && reason !== code && !isBareStatusText(reason) ? reason : ''
    return {
      issue: detail || 'That request could not be processed.',
      why: 'The Byte service rejected the request as invalid, often an id that does not exist, or a parameter out of range.',
      next: 'check the id/arguments (bytevion requests lists valid ids), then retry',
    }
  }
  if (status && status >= 400) {
    const detail = reason && reason !== code && !isBareStatusText(reason) ? reason : ''
    return {
      issue: detail || 'That request was rejected.',
      why: `The Byte service returned HTTP ${status}.`,
      next: 'bytevion doctor',
    }
  }

  return { issue: err.message || 'Something went wrong.', why: `Error code: ${err.code}`, next: 'bytevion doctor' }
}

// A compact, left-accent error panel. picocolors auto-disables under NO_COLOR, so this
// degrades to clean monochrome text in plain terminals. The raw BYTE_* code is shown so
// it can be quoted in a bug report or matched against docs, without cluttering the lead.
// The server request id, when present, is shown on a `Req:` line for support correlation.
export function renderErrorPanel(f: Friendly, code?: string, requestId?: string): string {
  const bar = pc.red('▌')
  const lines = [
    `${bar} ${pc.bold(pc.red('Byte hit a problem'))}`,
    `${bar} ${f.issue}`,
    `${bar}`,
    `${bar} ${pc.dim('Why ')}  ${f.why}`,
    `${bar} ${pc.dim('Next')}  ${pc.cyan(f.next)}`,
  ]
  if (code) lines.push(`${bar} ${pc.dim('Code')}  ${pc.dim(code)}`)
  if (requestId) lines.push(`${bar} ${pc.dim('Req ')}  ${pc.dim(requestId)}`)
  return `\n${lines.join('\n')}\n`
}
