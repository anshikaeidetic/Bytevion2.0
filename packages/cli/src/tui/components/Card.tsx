import { Box, Text } from 'ink'
import React from 'react'

import { tones } from '../theme.js'

interface CardProps {
  label: string
  hint?: string
  blurb?: string
  focused: boolean
  ascii: boolean
  plainColor: boolean
}

// A selectable card: when focused it grows a left accent bar and brightens the label; the hint
// sits inline (dim) and an optional blurb wraps underneath. Unfocused cards stay quiet so the
// selection reads at a glance. The bar is a solid block (unicode) or '|' (ascii).
export function Card({ label, hint, blurb, focused, ascii, plainColor }: CardProps): React.ReactElement {
  const tone = tones(plainColor)
  const bar = ascii ? '|' : '▌'
  const accent = focused ? tone.accent : undefined

  return (
    <Box flexDirection="column">
      <Box flexDirection="row">
        <Text color={focused ? tone.accent : tone.muted}>{focused ? bar : ' '}</Text>
        <Text> </Text>
        <Text bold={focused} color={accent}>
          {label}
        </Text>
        {hint ? <Text color={tone.muted}>{`  ${hint}`}</Text> : null}
      </Box>
      {blurb ? (
        <Box flexDirection="row">
          <Text>{'   '}</Text>
          <Text color={tone.muted} dimColor wrap="wrap">
            {blurb}
          </Text>
        </Box>
      ) : null}
    </Box>
  )
}
