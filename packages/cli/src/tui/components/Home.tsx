import { Box, Text, useApp, useInput } from 'ink'
import TextInput from 'ink-text-input'
import React from 'react'

import type { HomeData, HomeResult } from '../contract.js'
import { glyphs, gradient, tones } from '../theme.js'
import { Brand } from './Brand.js'
import { Picker, type PickItem } from './Picker.js'

// Actions that need a single text argument before they can run, with the prompt label and the
// same defaults the clack menu used — so the Ink path collects them inline rather than firing a
// command that would fail oclif's required-arg check.
const NEEDS_INPUT: Record<string, { label: string; placeholder: string; fallback: string }> = {
  run: { label: 'Prompt', placeholder: 'hello from byte', fallback: 'hello from byte' },
  compare: { label: 'Prompt to compare', placeholder: 'Summarize the latest changes', fallback: 'Summarize the latest changes' },
  'keys:create': { label: 'Key name', placeholder: 'cli', fallback: 'cli' },
}

interface HomeProps {
  signedIn: boolean
  data: HomeData
  ascii: boolean
  plainColor: boolean
  version: string
  onDone: (result: HomeResult) => void
}

const fmtUsd = (n: number): string => `$${(Number.isFinite(n) ? n : 0).toFixed(n >= 1 ? 2 : 4)}`
const fmtNum = (v: number): string => {
  const n = Number.isFinite(v) ? v : 0
  const abs = Math.abs(n)
  if (abs >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`
  if (abs >= 1_000) return `${(n / 1_000).toFixed(1)}K`
  return String(Math.round(n))
}
const fmtPct = (v: number | undefined): string | undefined => {
  if (v === undefined || !Number.isFinite(v)) return undefined
  const scaled = v <= 1 ? v * 100 : v
  return `${scaled.toFixed(1)}%`
}

// Block sparkline driven by the theme ramp. Each value maps to a glyph and gets a per-column
// color from the cyan→blue gradient so the series reads as a little branded bar chart.
function Sparkline({ values, ascii, plainColor }: { values: number[]; ascii: boolean; plainColor: boolean }): React.ReactElement {
  const g = glyphs(ascii)
  const nums = values.map((v) => (Number.isFinite(v) ? v : 0))
  if (!nums.length) return <Text color={tones(plainColor).muted}>no activity yet</Text>
  const max = Math.max(...nums)
  const min = Math.min(...nums)
  const span = max - min || 1
  const ramp = gradient(nums.length)
  return (
    <Text>
      {nums.map((v, i) => {
        const idx = Math.round(((v - min) / span) * (g.spark.length - 1))
        const ch = g.spark[Math.max(0, Math.min(g.spark.length - 1, idx))]
        return (
          <Text key={i} color={plainColor ? undefined : ramp[i]}>
            {ch}
          </Text>
        )
      })}
    </Text>
  )
}

// Eases the saved-$ figure from 0 → target over ~700ms on mount, a small touch of life when the
// screen opens. Disabled under ascii/plainColor (and when nothing was saved) so it never
// animates a static or non-color terminal — those just show the final number immediately.
function useSavingsTicker(target: number, animate: boolean): number {
  const [value, setValue] = React.useState(animate ? 0 : target)
  React.useEffect(() => {
    if (!animate || target <= 0) {
      setValue(target)
      return
    }
    const duration = 700
    const stepMs = 40
    const steps = Math.max(1, Math.round(duration / stepMs))
    let frame = 0
    const id = setInterval(() => {
      frame += 1
      const t = frame / steps
      // ease-out cubic
      const eased = 1 - Math.pow(1 - t, 3)
      setValue(t >= 1 ? target : target * eased)
      if (frame >= steps) clearInterval(id)
    }, stepMs)
    return () => clearInterval(id)
  }, [target, animate])
  return value
}

const Row = ({ label, children, plainColor }: { label: string; children: React.ReactNode; plainColor: boolean }): React.ReactElement => {
  const tone = tones(plainColor)
  return (
    <Box flexDirection="row">
      <Box width={11}>
        <Text color={tone.muted}>{label}</Text>
      </Box>
      <Text>{children}</Text>
    </Box>
  )
}

// The live home dashboard. A bordered card carries identity, providers, the masked key, a
// gateway health dot, and a 7-day savings sparkline with an animated total; below it a
// quick-actions Picker resolves to {status:'action'} (run a command) or {status:'exit'}.
export function Home({ signedIn, data, ascii, plainColor, version, onDone }: HomeProps): React.ReactElement {
  const g = glyphs(ascii)
  const tone = tones(plainColor)
  const { exit } = useApp()

  const hasSavings = data.savingsSeries.some((v) => v > 0) || data.savedTotal > 0
  const animate = !ascii && !plainColor && hasSavings
  const saved = useSavingsTicker(data.savedTotal, animate)

  // When a chosen action needs a text argument, we switch into an inline input phase rather than
  // resolving immediately. null = the quick-actions menu is showing.
  const [pending, setPending] = React.useState<string | null>(null)
  const [inputValue, setInputValue] = React.useState('')

  // Ctrl-C / Esc / q → exit. Disabled while typing so those chars reach the TextInput. Picker
  // owns Up/Down/Enter on the menu; this only adds the escapes.
  useInput(
    (input, key) => {
      if (key.escape || input === 'q' || (key.ctrl && input === 'c')) {
        exit()
        onDone({ status: 'exit' })
      }
    },
    { isActive: pending === null },
  )

  const gateway =
    data.gateway === 'healthy'
      ? { color: tone.ok, text: 'healthy' }
      : data.gateway === 'down'
        ? { color: tone.bad, text: 'unreachable' }
        : { color: tone.muted, text: 'unknown' }

  const actions: PickItem[] = [
    { value: 'setup', label: 'Set up Byte', hint: 'guided' },
    { value: 'providers:add', label: 'Connect a provider' },
    { value: 'keys:create', label: 'Create a Byte key' },
    { value: 'integrate', label: 'Connect a tool' },
    { value: 'run', label: 'Run a test prompt' },
    { value: 'compare', label: 'Compare direct vs Byte', hint: 'prove the win' },
    { value: 'usage', label: 'View usage' },
    { value: signedIn ? 'logout' : 'login', label: signedIn ? 'Sign out' : 'Sign in' },
    { value: 'exit', label: 'Exit' },
  ]

  const onAction = (value: string): void => {
    if (value === 'exit') {
      exit()
      onDone({ status: 'exit' })
      return
    }
    if (NEEDS_INPUT[value]) {
      setInputValue('')
      setPending(value)
      return
    }
    exit()
    onDone({ status: 'action', commandId: value, argv: [] })
  }

  const submitInput = (commandId: string, raw: string): void => {
    const spec = NEEDS_INPUT[commandId]
    const argv = [raw.trim() || spec.fallback]
    exit()
    onDone({ status: 'action', commandId, argv })
  }

  // Inline input phase: a single labelled TextInput for run/compare/keys:create.
  if (pending) {
    const spec = NEEDS_INPUT[pending]
    return (
      <Box flexDirection="column">
        <Text color={tone.accent} bold>
          {spec.label}
        </Text>
        <Box marginTop={1} flexDirection="row">
          <Text color={tone.accent}>{g.arrow} </Text>
          <TextInput
            value={inputValue}
            onChange={setInputValue}
            placeholder={spec.placeholder}
            onSubmit={(v) => submitInput(pending, v)}
          />
        </Box>
        <Text color={tone.muted}>Enter to run</Text>
      </Box>
    )
  }

  return (
    <Box flexDirection="column">
      <Box flexDirection="column" borderStyle={g.border} borderColor={tone.accent} paddingX={2} paddingY={1}>
        <Brand ascii={ascii} plainColor={plainColor} version={version} />
        <Box marginTop={1} flexDirection="column">
          <Row label="Account" plainColor={plainColor}>
            {signedIn ? (
              <Text>
                {data.email ?? 'you'}
                {data.org ? <Text color={tone.muted}>{`  ·  ${data.org}`}</Text> : null}
              </Text>
            ) : (
              <Text color={tone.warn}>not signed in</Text>
            )}
          </Row>
          <Row label="Providers" plainColor={plainColor}>
            {data.providers ? (
              <Text>
                {data.providers} connected
                {data.models ? <Text color={tone.muted}>{`  ·  ${data.models} models`}</Text> : null}
              </Text>
            ) : (
              <Text color={tone.muted}>—</Text>
            )}
          </Row>
          <Row label="Byte key" plainColor={plainColor}>
            {data.byteKeyMasked ? <Text color={tone.accent}>{data.byteKeyMasked}</Text> : <Text color={tone.muted}>—</Text>}
          </Row>
          <Row label="Gateway" plainColor={plainColor}>
            <Text color={gateway.color}>{g.filled}</Text>
            <Text>{` ${gateway.text}`}</Text>
          </Row>
          {hasSavings ? (
            <Box marginTop={1} flexDirection="row">
              <Box width={11}>
                <Text color={tone.muted}>7-day</Text>
              </Box>
              <Sparkline values={data.savingsSeries} ascii={ascii} plainColor={plainColor} />
              <Text>{'  '}</Text>
              <Text color={tone.ok}>{fmtUsd(saved)}</Text>
              <Text color={tone.muted}>{' saved  ·  '}</Text>
              <Text>{fmtNum(data.tokensTotal)}</Text>
              <Text color={tone.muted}> tokens</Text>
              {fmtPct(data.hitRate) ? <Text color={tone.muted}>{`  ·  ${fmtPct(data.hitRate)} cache hits`}</Text> : null}
            </Box>
          ) : null}
        </Box>
      </Box>

      <Box marginTop={1} flexDirection="column">
        <Text color={tone.muted}>{`What would you like to do?  ${g.divider}  ↑↓ move · enter select · q quit`}</Text>
        <Box marginTop={1}>
          <Picker
            items={actions}
            onSelect={onAction}
            ascii={ascii}
            plainColor={plainColor}
            initialValue={signedIn ? 'setup' : 'login'}
            pageSize={actions.length}
          />
        </Box>
      </Box>
    </Box>
  )
}
