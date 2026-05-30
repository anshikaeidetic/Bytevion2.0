import { Box, Text, useInput } from 'ink'
import Spinner from 'ink-spinner'
import React from 'react'

import type { PresetCardDTO } from '../contract.js'
import { glyphs, tones } from '../theme.js'
import { Card } from './Card.js'

interface PresetStepProps {
  cards: PresetCardDTO[]
  ascii: boolean
  plainColor: boolean
  busy: boolean
  initial?: string
  onSelect: (value: string) => void
}

// Optimization-mode picker rendered as stacked cards (label + hint + wrapped blurb). Up/Down
// moves focus, Enter applies. Default focus lands on the passed initial (or 'maximum').
export function PresetStep({ cards, ascii, plainColor, busy, initial = 'maximum', onSelect }: PresetStepProps): React.ReactElement {
  const g = glyphs(ascii)
  const tone = tones(plainColor)
  const startIdx = Math.max(0, cards.findIndex((c) => c.value === initial))
  const [cursor, setCursor] = React.useState(startIdx === -1 ? 0 : startIdx)

  useInput(
    (input, key) => {
      if (key.upArrow || input === 'k') setCursor((c) => (c - 1 + cards.length) % cards.length)
      else if (key.downArrow || input === 'j') setCursor((c) => (c + 1) % cards.length)
      else if (key.return) onSelect(cards[cursor].value)
    },
    { isActive: !busy },
  )

  if (busy) {
    return (
      <Box flexDirection="row">
        <Text color={tone.accent}>
          <Spinner type={ascii ? 'line' : 'dots'} />
        </Text>
        <Text> Applying the optimization mode…</Text>
      </Box>
    )
  }

  return (
    <Box flexDirection="column">
      <Text color={tone.accent} bold>
        Optimization mode
      </Text>
      <Text color={tone.muted}>{`How hard Byte optimizes every request.  ${g.divider}  ↑↓ move · enter apply`}</Text>
      <Box marginTop={1} flexDirection="column">
        {cards.map((c, i) => (
          <Box key={c.value} marginBottom={i < cards.length - 1 ? 1 : 0}>
            <Card label={c.label} hint={c.hint} blurb={c.blurb} focused={i === cursor} ascii={ascii} plainColor={plainColor} />
          </Box>
        ))}
      </Box>
    </Box>
  )
}
