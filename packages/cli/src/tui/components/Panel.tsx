import { Box, Text } from 'ink'
import React from 'react'

import { glyphs, tones } from '../theme.js'

type ToneName = 'accent' | 'ok' | 'warn' | 'bad' | 'muted'

interface PanelProps {
  title?: string
  tone?: ToneName
  ascii: boolean
  plainColor: boolean
  children: React.ReactNode
}

// A titled, bordered region. The border style follows the glyph set (round vs classic) and the
// border + title color follow the requested tone, degrading to the terminal default under
// plainColor. Used for the reveal-once key, errors, and grouped wizard content.
export function Panel({ title, tone = 'accent', ascii, plainColor, children }: PanelProps): React.ReactElement {
  const g = glyphs(ascii)
  const t = tones(plainColor)
  const color = t[tone]
  return (
    <Box
      flexDirection="column"
      borderStyle={g.border}
      borderColor={color}
      paddingX={1}
    >
      {title ? (
        <Box marginBottom={1}>
          <Text color={color} bold>
            {title}
          </Text>
        </Box>
      ) : null}
      {children}
    </Box>
  )
}
