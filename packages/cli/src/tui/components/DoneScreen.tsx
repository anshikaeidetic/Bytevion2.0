import { Box, Text, useInput } from 'ink'
import React from 'react'

import type { WizardSummary } from '../contract.js'
import { glyphs, gradient, tones } from '../theme.js'
import { Brand } from './Brand.js'

interface DoneScreenProps {
  summary: WizardSummary
  ascii: boolean
  plainColor: boolean
  version: string
  onClose: () => void
}

// The celebratory close-out. A big gradient check, a tidy summary of what got wired, and the
// exact next commands to run. The summary never over-claims: a provider that only saved (no
// models) says so, and tips adapt accordingly. Enter closes the wizard.
export function DoneScreen({ summary, ascii, plainColor, version, onClose }: DoneScreenProps): React.ReactElement {
  const g = glyphs(ascii)
  const tone = tones(plainColor)
  const ramp = gradient(3)

  useInput((_input, key) => {
    if (key.return || key.escape) onClose()
  })

  const providerLine =
    summary.provider === 'connected'
      ? { color: tone.ok, text: summary.model ? `connected · ${summary.model}` : 'connected' }
      : summary.provider === 'saved'
        ? { color: tone.warn, text: 'saved (finish the key/URL, then `bytevion providers test`)' }
        : summary.provider === 'failed'
          ? { color: tone.bad, text: 'failed' }
          : { color: tone.muted, text: 'skipped' }

  const tips: string[] = ['bytevion run "hello from byte"', 'bytevion usage']
  if (summary.provider === 'skipped') tips.unshift('bytevion providers add')
  if (summary.provider === 'saved') tips.unshift('bytevion providers test')

  const Line = ({ label, children }: { label: string; children: React.ReactNode }): React.ReactElement => (
    <Box flexDirection="row">
      <Box width={12}>
        <Text color={tone.muted}>{label}</Text>
      </Box>
      <Text>{children}</Text>
    </Box>
  )

  return (
    <Box flexDirection="column">
      <Box flexDirection="row" alignItems="center">
        <Text bold color={plainColor ? undefined : ramp[0]}>
          {g.check}
        </Text>
        <Text> </Text>
        <Text bold color={tone.ok}>
          Setup complete.
        </Text>
      </Box>

      <Box marginTop={1} flexDirection="column" borderStyle={g.border} borderColor={tone.ok} paddingX={2} paddingY={1}>
        <Brand ascii={ascii} plainColor={plainColor} version={version} tagline="you are wired up" />
        <Box marginTop={1} flexDirection="column">
          <Line label="Provider">
            <Text color={providerLine.color}>{providerLine.text}</Text>
          </Line>
          {summary.model ? (
            <Line label="Model">
              <Text>{summary.model}</Text>
            </Line>
          ) : null}
          <Line label="Mode">
            <Text>{summary.preset}</Text>
            <Text color={tone.muted}> applied</Text>
          </Line>
          <Line label="Byte key">
            <Text color={summary.byteKeyCreated ? tone.ok : tone.muted}>{summary.byteKeyCreated ? 'created' : '—'}</Text>
          </Line>
          {summary.connect ? (
            <Line label="Tool">
              <Text color={tone.accent}>{summary.connect}</Text>
              <Text color={tone.muted}> queued</Text>
            </Line>
          ) : null}
        </Box>
      </Box>

      <Box marginTop={1} flexDirection="column">
        <Text color={tone.muted}>Next</Text>
        {tips.map((t) => (
          <Box key={t} flexDirection="row">
            <Text color={tone.accent}>{`  ${g.arrow} `}</Text>
            <Text color={tone.accent}>{t}</Text>
          </Box>
        ))}
      </Box>

      <Box marginTop={1}>
        <Text color={tone.muted}>Press enter to finish</Text>
      </Box>
    </Box>
  )
}
