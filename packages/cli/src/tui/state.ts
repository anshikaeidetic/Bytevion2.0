// Pure wizard state machine. No react, no ink, no Date.now / Math.random — every transition
// is a deterministic function of (state, action) so the whole flow is unit-testable without a
// terminal. The App component owns the side effects (calling ports) and dispatches results
// back in here. Errors are NON-FATAL: an ERROR action records what broke and keeps the current
// step mounted so the user can retry, never unwinding the wizard.

import type { WizardSummary } from './contract.js'

export type Step =
  | 'welcome'
  | 'signin'
  | 'provider'
  | 'model'
  | 'key'
  | 'preset'
  | 'integrate'
  | 'done'

export const STEPS: Step[] = ['welcome', 'signin', 'provider', 'model', 'key', 'preset', 'integrate', 'done']

export type ProviderStatus = 'connected' | 'saved' | 'skipped' | 'failed' | 'pending'

export interface State {
  step: Step
  busy: boolean
  error?: { from: Step; message: string }
  signedIn: boolean
  email?: string
  providerChoice?: string
  baseUrl?: string
  providerStatus: ProviderStatus
  connId?: number
  models: any[]
  model?: string
  preset: string
  byteKey?: string
  byteKeyRevealed: boolean
  connect?: string
}

export interface Initial {
  signedIn: boolean
  email?: string
  byteKey?: string
}

export function initialState(initial: Initial): State {
  return {
    step: 'welcome',
    busy: false,
    signedIn: initial.signedIn,
    email: initial.email,
    providerStatus: 'pending',
    models: [],
    preset: 'maximum',
    byteKey: initial.byteKey,
    byteKeyRevealed: false,
  }
}

export type Action =
  | { type: 'NEXT' }
  | { type: 'BUSY'; busy: boolean }
  | { type: 'ERROR'; from: Step; message: string }
  | { type: 'CLEAR_ERROR' }
  | { type: 'SIGNED_IN'; email?: string }
  | { type: 'PICK_PROVIDER'; id: string; baseUrl?: string }
  | { type: 'PROVIDER_RESULT'; status: 'connected' | 'saved' | 'failed'; models: any[]; connId?: number }
  | { type: 'PROVIDER_SKIP' }
  | { type: 'PROVIDER_RETRY' } // back to the provider key entry, keep the chosen provider
  | { type: 'PICK_MODEL'; model: string }
  | { type: 'KEY_CREATED'; key: string }
  | { type: 'REVEAL_KEY' }
  | { type: 'PICK_PRESET'; preset: string }
  | { type: 'PICK_CONNECT'; connect?: string }
  | { type: 'GOTO'; step: Step }

function advance(step: Step): Step {
  const i = STEPS.indexOf(step)
  return i >= 0 && i < STEPS.length - 1 ? STEPS[i + 1] : step
}

export function reducer(state: State, action: Action): State {
  switch (action.type) {
    case 'BUSY':
      return { ...state, busy: action.busy }

    // Non-fatal: surface the message, drop the busy flag, stay on the same step.
    case 'ERROR':
      return { ...state, busy: false, error: { from: action.from, message: action.message } }

    case 'CLEAR_ERROR':
      return { ...state, error: undefined }

    case 'NEXT':
      return { ...state, step: advance(state.step), error: undefined }

    case 'GOTO':
      return { ...state, step: action.step, error: undefined }

    case 'SIGNED_IN':
      return { ...state, busy: false, signedIn: true, email: action.email ?? state.email, error: undefined, step: 'provider' }

    case 'PICK_PROVIDER':
      return { ...state, providerChoice: action.id, baseUrl: action.baseUrl, error: undefined }

    case 'PROVIDER_RESULT': {
      const models = action.models ?? []
      // Connected with models → go pick one. Saved/connected without models → skip the model
      // step and move on; the summary will say "saved" so we never over-claim success.
      const next: Step = action.status === 'connected' && models.length ? 'model' : 'key'
      return {
        ...state,
        busy: false,
        error: undefined,
        providerStatus: action.status,
        models,
        connId: action.connId,
        step: next,
      }
    }

    case 'PROVIDER_SKIP':
      return { ...state, busy: false, error: undefined, providerStatus: 'skipped', models: [], step: 'key' }

    // Stay on the provider step so the key entry remounts for another attempt.
    case 'PROVIDER_RETRY':
      return { ...state, busy: false, error: undefined, providerStatus: 'pending', step: 'provider' }

    case 'PICK_MODEL':
      return { ...state, model: action.model, error: undefined, step: 'key' }

    case 'KEY_CREATED':
      return { ...state, busy: false, byteKey: action.key, byteKeyRevealed: true, error: undefined }

    case 'REVEAL_KEY':
      return { ...state, byteKeyRevealed: true }

    case 'PICK_PRESET':
      return { ...state, preset: action.preset, error: undefined, step: 'integrate' }

    case 'PICK_CONNECT':
      return { ...state, connect: action.connect, error: undefined, step: 'done' }

    default:
      return state
  }
}

export function selectSummary(state: State): WizardSummary {
  const provider: WizardSummary['provider'] =
    state.providerStatus === 'pending' ? 'skipped' : (state.providerStatus as WizardSummary['provider'])
  return {
    model: state.model,
    provider,
    preset: state.preset,
    byteKeyCreated: Boolean(state.byteKey),
    connect: state.connect && state.connect !== 'skip' ? state.connect : undefined,
  }
}
