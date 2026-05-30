import { Box, Text, useInput } from 'ink'
import TextInput from 'ink-text-input'
import Spinner from 'ink-spinner'
import React from 'react'

import { glyphs, tones } from '../theme.js'
import { Panel } from './Panel.js'

interface KeyStepProps {
  ascii: boolean
  plainColor: boolean
  busy: boolean
  preset: string
  existingKey?: string
  byteKey?: string // set once created (or pre-existing) → reveal panel
  onCreate: (name: string) => void
  onContinue: () => void
}

// Byte key step. If a key already exists we skip straight to a continue prompt; otherwise the
// user names the key, it's created via the port, then revealed ONCE in a panel with the
// "copy it now" warning. Enter past the reveal advances the wizard.
export function KeyStep({ ascii, plainColor, busy, byteKey, existingKey, onCreate, onContinue }: KeyStepProps): React.ReactElement {
  const g = glyphs(ascii)
  const tone = tones(plainColor)
  const [name, setName] = React.useState('cli')
  const revealed = Boolean(byteKey)

  // Once a key is on screen, Enter continues. (TextInput is unmounted by then, so this hook
  // owns the keystroke.)
  useInput(
    (_input, key) => {
      if (key.return) onContinue()
    },
    { isActive: revealed },
  )

  if (busy) {
    return (
      <Box flexDirection="row">
        <Text color={tone.accent}>
          <Spinner type={ascii ? 'line' : 'dots'} />
        </Text>
        <Text> Creating your Byte key…</Text>
      </Box>
    )
  }

  if (revealed && byteKey) {
    return (
      <Box flexDirection="column">
        <Panel title="Your Byte API key" tone="accent" ascii={ascii} plainColor={plainColor}>
          <Text color={tone.accent}>{byteKey}</Text>
          <Box marginTop={1}>
            <Text color={tone.warn}>{`${g.bullet} Copy it now — this is shown only once.`}</Text>
          </Box>
        </Panel>
        <Box marginTop={1}>
          <Text color={tone.muted}>Press enter to continue</Text>
        </Box>
      </Box>
    )
  }

  if (existingKey) {
    return (
      <Box flexDirection="column">
        <Text color={tone.accent} bold>
          Byte key
        </Text>
        <Text color={tone.muted}>This profile already has a Byte key — reusing it.</Text>
        <Box marginTop={1}>
          <Text color={tone.muted}>Press enter to continue</Text>
        </Box>
        <EnterToContinue onContinue={onContinue} />
      </Box>
    )
  }

  const valid = name.trim().length > 0
  return (
    <Box flexDirection="column">
      <Text color={tone.accent} bold>
        Create a Byte key
      </Text>
      <Text color={tone.muted}>This is the key your tools and SDKs will use.</Text>
      <Box marginTop={1} flexDirection="row">
        <Text color={tone.muted}>Name </Text>
        <Text color={tone.accent}>{g.arrow} </Text>
        <TextInput
          value={name}
          onChange={setName}
          placeholder="cli"
          onSubmit={() => {
            if (valid) onCreate(name.trim() || 'cli')
          }}
        />
      </Box>
      <Text color={tone.muted}>Enter to create</Text>
    </Box>
  )
}

// Tiny helper: a hook-only Enter handler used when there is no TextInput to own the key.
function EnterToContinue({ onContinue }: { onContinue: () => void }): React.ReactElement {
  useInput((_input, key) => {
    if (key.return) onContinue()
  })
  return <Text> </Text>
}
