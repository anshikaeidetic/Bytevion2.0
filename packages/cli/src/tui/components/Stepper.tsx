import { Box, Text } from 'ink'
import React from 'react'

import { glyphs, tones } from '../theme.js'
import type { Step } from '../state.js'

interface StepperProps {
  current: Step
  ascii: boolean
  plainColor: boolean
}

// Ordered labels for the visible wizard steps. 'welcome' is the entry and 'done' the exit, so
// the progress dots track the seven meaningful stops in between (welcome folds into the first).
const ORDER: { step: Step; label: string }[] = [
  { step: 'welcome', label: 'Start' },
  { step: 'signin', label: 'Sign in' },
  { step: 'provider', label: 'Provider' },
  { step: 'model', label: 'Model' },
  { step: 'key', label: 'Key' },
  { step: 'preset', label: 'Mode' },
  { step: 'integrate', label: 'Connect' },
  { step: 'done', label: 'Done' },
]

// Horizontal 8-step tracker: completed steps get a filled tone-ok glyph, the active step a
// bright accent glyph + label, upcoming steps a muted empty glyph. Connectors are dim dividers.
export function Stepper({ current, ascii, plainColor }: StepperProps): React.ReactElement {
  const g = glyphs(ascii)
  const tone = tones(plainColor)
  const activeIdx = ORDER.findIndex((o) => o.step === current)

  return (
    <Box flexDirection="row" alignItems="center">
      {ORDER.map((o, i) => {
        const done = i < activeIdx
        const active = i === activeIdx
        const color = done ? tone.ok : active ? tone.accent : tone.muted
        const dot = done ? g.check : active ? g.filled : g.empty
        return (
          <Box key={o.step} flexDirection="row" alignItems="center">
            <Text color={color} bold={active}>
              {dot}
            </Text>
            <Text> </Text>
            <Text color={color} bold={active} dimColor={!active && !done}>
              {o.label}
            </Text>
            {i < ORDER.length - 1 ? <Text color={tone.muted}>{`  ${g.divider}  `}</Text> : null}
          </Box>
        )
      })}
    </Box>
  )
}
