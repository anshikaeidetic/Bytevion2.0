import { Box, Text } from 'ink'
import TextInput from 'ink-text-input'
import Spinner from 'ink-spinner'
import React from 'react'

import type { ProviderPresetDTO, WizardPorts } from '../contract.js'
import { glyphs, tones } from '../theme.js'
import { Picker, type PickItem } from './Picker.js'

interface ProviderStepProps {
  presets: ProviderPresetDTO[]
  ports: WizardPorts
  ascii: boolean
  plainColor: boolean
  busy: boolean
  error?: string
  onConnected: (r: { status: 'connected' | 'saved' | 'failed'; models: any[]; connId?: number }) => void
  onSkip: () => void
  onBusy: (busy: boolean) => void
  onError: (message: string) => void
}

type Phase = 'pick' | 'baseUrl' | 'apiKey' | 'connecting' | 'recover'

// Provider connection step. Walks: choose a provider (searchable) → optional base-URL for
// custom/advanced presets → masked API key (live non-empty validation) → spinner while the port
// runs → on success hand back the models; on a saved-but-no-models result, drop into a
// retry/keep/skip recovery picker so a failed import never passes as a clean success.
export function ProviderStep({
  presets,
  ports,
  ascii,
  plainColor,
  busy,
  error,
  onConnected,
  onSkip,
  onBusy,
  onError,
}: ProviderStepProps): React.ReactElement {
  const g = glyphs(ascii)
  const tone = tones(plainColor)
  const [phase, setPhase] = React.useState<Phase>('pick')
  const [preset, setPreset] = React.useState<ProviderPresetDTO | undefined>()
  const [baseUrl, setBaseUrl] = React.useState('')
  const [apiKey, setApiKey] = React.useState('')
  const [keyTouched, setKeyTouched] = React.useState(false)
  const [recover, setRecover] = React.useState<{ message: string; connId?: number } | undefined>()

  const items: PickItem[] = React.useMemo(
    () => [
      ...presets.map((p) => ({ value: p.id, label: p.label, hint: p.advanced ? 'advanced' : p.custom ? 'custom' : undefined })),
      { value: '__skip__', label: 'Skip — connect a provider later' },
    ],
    [presets],
  )

  const beginConnect = React.useCallback(
    async (chosen: ProviderPresetDTO, url: string | undefined, key: string) => {
      setPhase('connecting')
      onBusy(true)
      try {
        const res = await ports.connectProvider({
          id: chosen.id,
          label: chosen.label,
          baseUrl: url || chosen.base_url || undefined,
          apiKey: key,
          mode: chosen.gateway_mode,
        })
        if (res.status === 'connected' && res.models.length) {
          // Enable the first imported model right away so the gateway can route without a
          // follow-up BYTE_ALIAS_NOT_CONFIGURED on the first run.
          const first = res.models[0]
          if (first?.id) await ports.enableModel(first.id).catch(() => undefined)
          onConnected({ status: 'connected', models: res.models, connId: res.connId })
        } else if (res.status === 'failed') {
          setRecover({ message: res.error || 'Could not save the provider connection.', connId: res.connId })
          setPhase('recover')
          onBusy(false)
        } else {
          // saved (or connected w/o models): offer recovery rather than claiming success.
          setRecover({ message: res.error || 'Saved, but its models could not be loaded.', connId: res.connId })
          setPhase('recover')
          onBusy(false)
        }
      } catch (err: any) {
        setRecover({ message: err?.message ?? String(err) })
        setPhase('recover')
        onBusy(false)
      }
    },
    [ports, onBusy, onConnected],
  )

  const onPickProvider = (value: string): void => {
    if (value === '__skip__') {
      onSkip()
      return
    }
    const p = presets.find((x) => x.id === value)
    if (!p) return
    setPreset(p)
    setApiKey('')
    setKeyTouched(false)
    setBaseUrl(p.base_url || '')
    if (p.custom || !p.base_url) setPhase('baseUrl')
    else setPhase('apiKey')
  }

  const retryWithKey = React.useCallback(
    async (connId: number, key: string) => {
      setPhase('connecting')
      onBusy(true)
      try {
        const res = await ports.rotateAndTest(connId, key)
        if (res.models.length) {
          const first = res.models[0]
          if (first?.id) await ports.enableModel(first.id).catch(() => undefined)
          onConnected({ status: 'connected', models: res.models, connId })
        } else {
          setRecover({ message: res.error || 'Still no models returned.', connId })
          setPhase('recover')
          onBusy(false)
        }
      } catch (err: any) {
        setRecover({ message: err?.message ?? String(err), connId })
        setPhase('recover')
        onBusy(false)
      }
    },
    [ports, onBusy, onConnected],
  )

  // ---- render per phase ----
  if (phase === 'pick') {
    return (
      <Box flexDirection="column">
        <Text color={tone.accent} bold>
          Connect a provider
        </Text>
        <Text color={tone.muted}>Bring your own key — Byte routes through it. Type to filter.</Text>
        <Box marginTop={1}>
          <Picker items={items} onSelect={onPickProvider} ascii={ascii} plainColor={plainColor} search searchLabel="Provider" />
        </Box>
        {error ? <Text color={tone.bad}>{`${g.bullet} ${error}`}</Text> : null}
      </Box>
    )
  }

  if (phase === 'baseUrl' && preset) {
    const valid = baseUrl.trim().startsWith('http')
    return (
      <Box flexDirection="column">
        <Text color={tone.accent} bold>{`${preset.label} — base URL`}</Text>
        {preset.note ? <Text color={tone.warn}>{`${g.bullet} ${preset.note}`}</Text> : null}
        <Box marginTop={1} flexDirection="row">
          <Text color={tone.accent}>{g.arrow} </Text>
          <TextInput
            value={baseUrl}
            onChange={setBaseUrl}
            placeholder="https://api.example.com/v1"
            onSubmit={() => {
              if (valid) setPhase('apiKey')
            }}
          />
        </Box>
        {!valid ? <Text color={tone.muted}>Must be a URL (starts with http)</Text> : <Text color={tone.muted}>Enter to continue</Text>}
      </Box>
    )
  }

  if (phase === 'apiKey' && preset) {
    const valid = apiKey.trim().length > 0
    return (
      <Box flexDirection="column">
        <Text color={tone.accent} bold>{`${preset.label} — API key`}</Text>
        {preset.note ? <Text color={tone.warn}>{`${g.bullet} ${preset.note}`}</Text> : null}
        <Box marginTop={1} flexDirection="row">
          <Text color={tone.accent}>{g.arrow} </Text>
          <TextInput
            value={apiKey}
            mask="•"
            onChange={(v) => {
              setApiKey(v)
              setKeyTouched(true)
            }}
            placeholder="paste your key"
            onSubmit={() => {
              if (valid) void beginConnect(preset, baseUrl, apiKey)
            }}
          />
        </Box>
        {keyTouched && !valid ? <Text color={tone.bad}>Required</Text> : <Text color={tone.muted}>Enter to connect</Text>}
      </Box>
    )
  }

  if (phase === 'connecting' || busy) {
    return (
      <Box flexDirection="row">
        <Text color={tone.accent}>
          <Spinner type={ascii ? 'line' : 'dots'} />
        </Text>
        <Text>{` Connecting ${preset?.label ?? 'provider'}…`}</Text>
      </Box>
    )
  }

  // recover: saved but no models, or a hard failure — let the user retry the key, keep it, or skip.
  if (phase === 'recover' && recover) {
    const canRetry = recover.connId !== undefined
    return (
      <RecoverPhase
        message={recover.message}
        label={preset?.label ?? 'Provider'}
        canRetry={canRetry}
        ascii={ascii}
        plainColor={plainColor}
        onRetry={(key) => recover.connId !== undefined && retryWithKey(recover.connId, key)}
        onKeep={() => onConnected({ status: 'saved', models: [], connId: recover.connId })}
        onSkip={onSkip}
      />
    )
  }

  return <Text color={tone.muted}>…</Text>
}

// The retry/keep/skip recovery UI, with an inline masked key re-entry when "retry" is chosen.
function RecoverPhase({
  message,
  label,
  canRetry,
  ascii,
  plainColor,
  onRetry,
  onKeep,
  onSkip,
}: {
  message: string
  label: string
  canRetry: boolean
  ascii: boolean
  plainColor: boolean
  onRetry: (key: string) => void
  onKeep: () => void
  onSkip: () => void
}): React.ReactElement {
  const g = glyphs(ascii)
  const tone = tones(plainColor)
  const [mode, setMode] = React.useState<'choose' | 'retryKey'>('choose')
  const [key, setKey] = React.useState('')

  const options: PickItem[] = [
    ...(canRetry ? [{ value: 'retry', label: 'Re-enter the key and retry' }] : []),
    { value: 'keep', label: 'Keep it — I will pick a model later' },
    { value: 'skip', label: 'Skip the provider for now' },
  ]

  if (mode === 'retryKey') {
    const valid = key.trim().length > 0
    return (
      <Box flexDirection="column">
        <Text color={tone.accent} bold>{`${label} — API key`}</Text>
        <Box marginTop={1} flexDirection="row">
          <Text color={tone.accent}>{g.arrow} </Text>
          <TextInput
            value={key}
            mask="•"
            onChange={setKey}
            placeholder="paste your key"
            onSubmit={() => {
              if (valid) onRetry(key)
            }}
          />
        </Box>
        {!valid ? <Text color={tone.bad}>Required</Text> : <Text color={tone.muted}>Enter to retry</Text>}
      </Box>
    )
  }

  return (
    <Box flexDirection="column">
      <Text color={tone.warn}>{`${g.bullet} ${message}`}</Text>
      <Box marginTop={1}>
        <Picker
          items={options}
          ascii={ascii}
          plainColor={plainColor}
          onSelect={(v) => {
            if (v === 'retry') setMode('retryKey')
            else if (v === 'keep') onKeep()
            else onSkip()
          }}
        />
      </Box>
    </Box>
  )
}
