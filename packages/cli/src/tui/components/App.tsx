import { Box, Text, useApp, useInput } from 'ink'
import Spinner from 'ink-spinner'
import React from 'react'

import type { WizardIslandProps, WizardResult } from '../contract.js'
import { initialState, reducer, selectSummary, type Step } from '../state.js'
import { glyphs, tones } from '../theme.js'
import { Brand } from './Brand.js'
import { DoneScreen } from './DoneScreen.js'
import { KeyStep } from './KeyStep.js'
import { Picker, type PickItem } from './Picker.js'
import { PresetStep } from './PresetStep.js'
import { ProviderStep } from './ProviderStep.js'
import { Stepper } from './Stepper.js'

interface AppProps extends WizardIslandProps {
  onDone: (result: WizardResult) => void
}

// Tools offered at the integrate step — mirrors the clack setup list so both paths wire the
// same harnesses.
const TOOLS: PickItem[] = [
  { value: 'skip', label: 'Skip for now' },
  { value: 'opencode', label: 'opencode' },
  { value: 'claude-code', label: 'Claude Code' },
  { value: 'codex', label: 'Codex CLI' },
  { value: 'cursor', label: 'Cursor' },
  { value: 'cline', label: 'Cline' },
  { value: 'aider', label: 'Aider' },
]

// The wizard root. Owns the reducer + all side effects (it calls the ports and dispatches the
// results), draws the brand + 8-step stepper + the active step, and resolves the island Promise
// via onDone. Ctrl-C / Esc at any step → {status:'cancelled'} so nothing is half-applied
// without the user knowing.
export function App({
  plainColor,
  ascii,
  version,
  initial,
  ports,
  providerPresets,
  presetCards,
  onDone,
}: AppProps): React.ReactElement {
  const g = glyphs(ascii)
  const tone = tones(plainColor)
  const { exit } = useApp()
  const [state, dispatch] = React.useReducer(reducer, initial, initialState)

  const finish = React.useCallback(
    (result: WizardResult) => {
      exit()
      onDone(result)
    },
    [exit, onDone],
  )

  useInput((input, key) => {
    if (key.escape || (key.ctrl && input === 'c')) finish({ status: 'cancelled' })
  })

  // ---- welcome: Enter to begin (skip sign-in if already authed) ----
  const beginWelcome = React.useCallback(() => {
    dispatch({ type: 'GOTO', step: initial.signedIn ? 'provider' : 'signin' })
  }, [initial.signedIn])

  // ---- sign-in: run the device-login port ----
  const runSignIn = React.useCallback(async () => {
    dispatch({ type: 'BUSY', busy: true })
    try {
      const r = await ports.signIn()
      dispatch({ type: 'SIGNED_IN', email: r.email })
    } catch (err: any) {
      dispatch({ type: 'ERROR', from: 'signin', message: err?.message ?? String(err) })
    }
  }, [ports])

  // ---- key: create via the port, reveal once ----
  const createKey = React.useCallback(
    async (name: string) => {
      dispatch({ type: 'BUSY', busy: true })
      try {
        const r = await ports.createByteKey(name, state.preset)
        dispatch({ type: 'KEY_CREATED', key: r.key })
      } catch (err: any) {
        dispatch({ type: 'ERROR', from: 'key', message: err?.message ?? String(err) })
      }
    },
    [ports, state.preset],
  )

  // ---- preset: apply to the org, then advance ----
  const applyPreset = React.useCallback(
    async (preset: string) => {
      dispatch({ type: 'BUSY', busy: true })
      try {
        await ports.applyPreset(preset)
      } catch {
        // The clack path also treats this as best-effort; never block the wizard on it.
      }
      dispatch({ type: 'PICK_PRESET', preset })
    },
    [ports],
  )

  return (
    <Box flexDirection="column">
      <Brand ascii={ascii} plainColor={plainColor} version={version} />
      <Box marginTop={1}>
        <Stepper current={state.step} ascii={ascii} plainColor={plainColor} />
      </Box>
      <Box marginTop={1} flexDirection="column">
        <StepBody
          state={state}
          ascii={ascii}
          plainColor={plainColor}
          version={version}
          ports={ports}
          providerPresets={providerPresets}
          presetCards={presetCards}
          tools={TOOLS}
          dispatch={dispatch}
          onBeginWelcome={beginWelcome}
          onSignIn={runSignIn}
          onCreateKey={createKey}
          onApplyPreset={applyPreset}
          onFinish={finish}
          glyphArrow={g.arrow}
          glyphBullet={g.bullet}
          muted={tone.muted}
          accent={tone.accent}
          bad={tone.bad}
        />
      </Box>
      {state.error ? (
        <Box marginTop={1}>
          <Text color={tone.bad}>{`${g.bullet} ${state.error.message}`}</Text>
        </Box>
      ) : null}
      <Box marginTop={1}>
        <Text color={tone.muted}>{`esc cancel  ${g.divider}  Byte never claims success it can't prove`}</Text>
      </Box>
    </Box>
  )
}

// Step router. Kept as a plain function (not a component) so the parent owns all hooks/state and
// the per-step UI stays declarative.
function StepBody(props: {
  state: ReturnType<typeof initialState>
  ascii: boolean
  plainColor: boolean
  version: string
  ports: AppProps['ports']
  providerPresets: AppProps['providerPresets']
  presetCards: AppProps['presetCards']
  tools: PickItem[]
  dispatch: React.Dispatch<any>
  onBeginWelcome: () => void
  onSignIn: () => void
  onCreateKey: (name: string) => void
  onApplyPreset: (preset: string) => void
  onFinish: (r: WizardResult) => void
  glyphArrow: string
  glyphBullet: string
  muted: string | undefined
  accent: string | undefined
  bad: string | undefined
}): React.ReactElement {
  const {
    state,
    ascii,
    plainColor,
    version,
    ports,
    providerPresets,
    presetCards,
    tools,
    dispatch,
    onBeginWelcome,
    onSignIn,
    onCreateKey,
    onApplyPreset,
    onFinish,
    muted,
    accent,
  } = props

  switch (state.step) {
    case 'welcome':
      return <WelcomeStep signedIn={state.signedIn} email={state.email} accent={accent} muted={muted} onBegin={onBeginWelcome} />

    case 'signin':
      return <SignInStep busy={state.busy} ascii={ascii} accent={accent} muted={muted} onSignIn={onSignIn} />

    case 'provider':
      return (
        <ProviderStep
          presets={providerPresets}
          ports={ports}
          ascii={ascii}
          plainColor={plainColor}
          busy={state.busy}
          error={state.error?.from === 'provider' ? state.error.message : undefined}
          onConnected={(r) => dispatch({ type: 'PROVIDER_RESULT', status: r.status, models: r.models, connId: r.connId })}
          onSkip={() => dispatch({ type: 'PROVIDER_SKIP' })}
          onBusy={(busy) => dispatch({ type: 'BUSY', busy })}
          onError={(message) => dispatch({ type: 'ERROR', from: 'provider', message })}
        />
      )

    case 'model':
      return (
        <ModelStep
          models={state.models}
          ascii={ascii}
          plainColor={plainColor}
          accent={accent}
          muted={muted}
          onPick={(model) => dispatch({ type: 'PICK_MODEL', model })}
        />
      )

    case 'key':
      return (
        <KeyStep
          ascii={ascii}
          plainColor={plainColor}
          busy={state.busy}
          preset={state.preset}
          byteKey={state.byteKeyRevealed ? state.byteKey : undefined}
          existingKey={!state.byteKeyRevealed ? state.byteKey : undefined}
          onCreate={onCreateKey}
          onContinue={() => dispatch({ type: 'NEXT' })}
        />
      )

    case 'preset':
      return (
        <PresetStep
          cards={presetCards}
          ascii={ascii}
          plainColor={plainColor}
          busy={state.busy}
          initial={state.preset}
          onSelect={onApplyPreset}
        />
      )

    case 'integrate':
      return (
        <IntegrateStep
          tools={tools}
          ascii={ascii}
          plainColor={plainColor}
          accent={accent}
          muted={muted}
          onPick={(connect) => dispatch({ type: 'PICK_CONNECT', connect })}
        />
      )

    case 'done':
      return (
        <DoneScreen
          summary={selectSummary(state)}
          ascii={ascii}
          plainColor={plainColor}
          version={version}
          onClose={() => onFinish({ status: 'done', summary: selectSummary(state) })}
        />
      )

    default:
      return <Text> </Text>
  }
}

function WelcomeStep({
  signedIn,
  email,
  accent,
  muted,
  onBegin,
}: {
  signedIn: boolean
  email?: string
  accent: string | undefined
  muted: string | undefined
  onBegin: () => void
}): React.ReactElement {
  useInput((_input, key) => {
    if (key.return) onBegin()
  })
  return (
    <Box flexDirection="column">
      <Text color={accent} bold>
        Welcome to Byte
      </Text>
      <Text color={muted}>Sign in, connect a provider, create a key, pick a mode, and wire a tool — a few keystrokes.</Text>
      {signedIn ? <Text color={muted}>{`Already signed in${email ? ` as ${email}` : ''}.`}</Text> : null}
      <Box marginTop={1}>
        <Text color={muted}>Press enter to begin</Text>
      </Box>
    </Box>
  )
}

function SignInStep({
  busy,
  ascii,
  accent,
  muted,
  onSignIn,
}: {
  busy: boolean
  ascii: boolean
  accent: string | undefined
  muted: string | undefined
  onSignIn: () => void
}): React.ReactElement {
  useInput(
    (_input, key) => {
      if (key.return) onSignIn()
    },
    { isActive: !busy },
  )
  if (busy) {
    return (
      <Box flexDirection="row">
        <Text color={accent}>
          <Spinner type={ascii ? 'line' : 'dots'} />
        </Text>
        <Text> Opening your browser — approve the device there…</Text>
      </Box>
    )
  }
  return (
    <Box flexDirection="column">
      <Text color={accent} bold>
        Sign in
      </Text>
      <Text color={muted}>We'll open your browser for a one-time device approval.</Text>
      <Box marginTop={1}>
        <Text color={muted}>Press enter to sign in</Text>
      </Box>
    </Box>
  )
}

function ModelStep({
  models,
  ascii,
  plainColor,
  accent,
  muted,
  onPick,
}: {
  models: any[]
  ascii: boolean
  plainColor: boolean
  accent: string | undefined
  muted: string | undefined
  onPick: (model: string) => void
}): React.ReactElement {
  // BYTE-1: no slice cap. The Ink Picker windows + searches the full list, so a chat model
  // past index 50 stays selectable (the old `.slice(0, 50)` silently hid it). value stays the
  // byte alias. Chat-first ordering / modality tagging lives in the clack path (setup.ts),
  // which can reach lib/providers; this island is a separate build that must not import it.
  const items: PickItem[] = React.useMemo(
    () => models.map((m) => ({ value: m.byte_alias, label: m.byte_alias, hint: m.model_id })),
    [models],
  )
  return (
    <Box flexDirection="column">
      <Text color={accent} bold>
        Default model
      </Text>
      <Text color={muted}>Pick the model your tools route to by default. Type to filter.</Text>
      <Box marginTop={1}>
        <Picker items={items} onSelect={onPick} ascii={ascii} plainColor={plainColor} search searchLabel="Model" />
      </Box>
    </Box>
  )
}

function IntegrateStep({
  tools,
  ascii,
  plainColor,
  accent,
  muted,
  onPick,
}: {
  tools: PickItem[]
  ascii: boolean
  plainColor: boolean
  accent: string | undefined
  muted: string | undefined
  onPick: (connect: string) => void
}): React.ReactElement {
  return (
    <Box flexDirection="column">
      <Text color={accent} bold>
        Connect a coding tool
      </Text>
      <Text color={muted}>Wire a harness now, or skip and do it later with `bytevion integrate`.</Text>
      <Box marginTop={1}>
        <Picker items={tools} onSelect={onPick} ascii={ascii} plainColor={plainColor} initialValue="skip" />
      </Box>
    </Box>
  )
}
