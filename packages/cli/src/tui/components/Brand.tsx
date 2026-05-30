import { Box, Text } from 'ink'
import React from 'react'

import { glyphs, gradient, tones } from '../theme.js'

interface BrandProps {
  ascii: boolean
  plainColor: boolean
  version: string
  tagline?: string
}

// The Byte signature: a dim `›b_` prompt glyph followed by BYTE rendered one character at a
// time across the cyan→blue gradient, with a muted tagline + version to the right. Under
// plainColor the gradient collapses to bold plain text; under ascii the glyph swaps to `>b_`.
export function Brand({ ascii, plainColor, version, tagline = 'optimization gateway' }: BrandProps): React.ReactElement {
  const g = glyphs(ascii)
  const tone = tones(plainColor)
  const letters = 'BYTE'.split('')
  const ramp = gradient(letters.length)

  return (
    <Box flexDirection="row" alignItems="center">
      <Text>
        <Text color={tone.muted}>{g.brand[0]}</Text>
        <Text color={tone.accent} bold>
          {g.brand[1]}
        </Text>
        <Text color={tone.muted}>{g.brand[2]}</Text>
      </Text>
      <Text> </Text>
      <Text>
        {letters.map((ch, i) => (
          <Text key={i} bold color={plainColor ? undefined : ramp[i]}>
            {ch}
          </Text>
        ))}
      </Text>
      <Text>  </Text>
      <Text color={tone.muted}>{tagline}</Text>
      <Text color={tone.muted}>{`  ·  v${version}`}</Text>
    </Box>
  )
}
