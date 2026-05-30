import pc from 'picocolors'

import { ByteError } from './errors'

export interface Friendly {
  issue: string
  why: string
  next: string
}

// Translates a ByteError (HTTP status + BYTE_* / provider detail code) into plain
// language a first-time user can act on: what happened, why, and the exact next
// command. The goal is that no error ever leaves someone stuck.
export function friendlyError(err: ByteError): Friendly {
  const code = (err.code || '').toUpperCase()
  const status = err.status

  const byCode: Record<string, Friendly> = {
    BYTE_AUTH_REQUIRED: {
      issue: 'You are not signed in yet.',
      why: 'This command needs your Byte account.',
      next: 'byte login',
    },
    BYTE_KEY_REQUIRED: {
      issue: 'This profile has no Byte API key.',
      why: 'Requests run through a Byte key so every optimization applies automatically.',
      next: 'byte keys create',
    },
    BYTE_API_OFFLINE: {
      issue: 'Could not reach the Byte service.',
      why: 'You may be offline, or the base URL is pointed somewhere unexpected.',
      next: 'byte doctor',
    },
    BYTE_MODEL_FETCH_FAILED: {
      issue: 'Your provider was saved, but its model list could not be loaded.',
      why: 'The provider URL or key looks unreachable right now — your connection is still saved.',
      next: 'byte providers test',
    },
    BYTE_AUTO_PAIR_INCOMPLETE: {
      issue: 'Compare needs a baseline↔Byte model pair.',
      why: 'No two priced models have comparison enabled yet, so there is nothing to compare against.',
      next: 'byte providers compare --all',
    },
    BYTE_MODEL_COMPARE_DISABLED: {
      issue: 'Comparison is turned off for this model.',
      why: 'A model must have comparison enabled to run the direct-vs-Byte lanes.',
      next: 'byte providers compare <alias>',
    },
    BYTE_DEVICE_DENIED: {
      issue: 'Sign-in was declined in the browser.',
      why: 'The device approval was rejected or closed.',
      next: 'byte login',
    },
    BYTE_DEVICE_EXPIRED: {
      issue: 'The sign-in code expired.',
      why: 'It was not approved in time.',
      next: 'byte login',
    },
  }
  if (byCode[code]) return byCode[code]

  if (status === 0) {
    return { issue: 'Could not reach the Byte service.', why: 'You may be offline.', next: 'byte doctor' }
  }
  if (status === 401 || status === 403) {
    return { issue: 'Your session or key was rejected.', why: 'It may have expired, been revoked, or be missing a scope.', next: 'byte login' }
  }
  if (status === 404) {
    return {
      issue: 'That route or model was not found.',
      why: 'The model may not be wired to your key, or the surface (e.g. /v1/messages) is not enabled for it.',
      next: 'byte doctor',
    }
  }
  if (status === 429) {
    return { issue: 'Rate limit reached.', why: 'Too many requests landed in a short window.', next: 'wait a few seconds, then retry' }
  }
  if (status && status >= 500) {
    return {
      issue: 'The service hit an error finishing your request.',
      why: 'This is on the Byte side, not your input — your key and provider are fine.',
      next: 'byte doctor   (then retry shortly)',
    }
  }

  return { issue: err.message || 'Something went wrong.', why: `Error code: ${err.code}`, next: 'byte doctor' }
}

// A compact, left-accent error panel. picocolors auto-disables under NO_COLOR, so this
// degrades to clean monochrome text in plain terminals.
export function renderErrorPanel(f: Friendly): string {
  const bar = pc.red('▌')
  const lines = [
    `${bar} ${pc.bold(pc.red('Byte hit a problem'))}`,
    `${bar} ${f.issue}`,
    `${bar}`,
    `${bar} ${pc.dim('Why ')}  ${f.why}`,
    `${bar} ${pc.dim('Next')}  ${pc.cyan(f.next)}`,
  ]
  return `\n${lines.join('\n')}\n`
}
