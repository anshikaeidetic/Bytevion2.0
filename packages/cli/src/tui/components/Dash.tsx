import { Box, Text, useApp, useInput } from 'ink'
import React from 'react'

import type { DashData } from '../contract.js'
import { glyphs, gradient, tones } from '../theme.js'
import { Panel } from './Panel.js'

interface DashProps {
  data: DashData
  ports: { refresh(): Promise<DashData> }
  ascii: boolean
  plainColor: boolean
  version: string
  onDone: (result: { status: 'fallback' | 'exit' }) => void
}

function Spark({ series, ascii, plainColor }: { series: number[]; ascii: boolean; plainColor: boolean }): React.ReactElement {
  const ramp = glyphs(ascii).spark
  const values = series.length ? series : [0]
  const max = Math.max(...values, 1)
  const cols = gradient(values.length)
  return (
    <Box>
      {values.map((value, i) => {
        const idx = Math.min(ramp.length - 1, Math.max(0, Math.round((value / max) * (ramp.length - 1))))
        return (
          <Text key={i} color={plainColor ? undefined : cols[i]}>
            {ramp[idx]}
          </Text>
        )
      })}
    </Box>
  )
}

// Dense live monitor: a brand/health header, a one-line metric strip with a savings sparkline,
// a Recent-requests panel beside an Optimizations panel, and a key-hint footer. Polls the
// injected refresh port every few seconds; q / Esc / Ctrl-C exits cleanly.
export function Dash({ data: initial, ports, ascii, plainColor, version, onDone }: DashProps): React.ReactElement {
  const { exit } = useApp()
  const [data, setData] = React.useState<DashData>(initial)
  const [tick, setTick] = React.useState(0)
  const t = tones(plainColor)
  const g = glyphs(ascii)

  React.useEffect(() => {
    let alive = true
    const timer = setInterval(() => {
      ports
        .refresh()
        .then((next) => {
          if (alive) {
            setData(next)
            setTick((n) => n + 1)
          }
        })
        .catch(() => undefined)
    }, 2500)
    return () => {
      alive = false
      clearInterval(timer)
    }
  }, [ports])

  useInput((input, key) => {
    if (input === 'q' || key.escape || (key.ctrl && input === 'c')) {
      onDone({ status: 'exit' })
      exit()
    }
  })

  const dot = data.gateway === 'healthy' ? t.ok : data.gateway === 'down' ? t.bad : t.muted
  const recent = data.recent.slice(0, 8)
  const activeCount = data.layers.filter((l) => l.active).length

  return (
    <Box flexDirection="column" paddingX={1}>
      <Box>
        <Text color={t.brandMid} bold>{g.brand.join('')} bytevion dash</Text>
        <Text color={t.muted}>v{version}  </Text>
        <Text color={dot}>{g.filled} {data.gateway}</Text>
        <Text color={t.muted}>   {data.email ?? ''}{data.org ? ` (${data.org})` : ''}</Text>
      </Box>
      <Box marginBottom={1}>
        <Text color={t.muted}>mode </Text><Text color={t.accent}>{data.mode ?? 'maximum'}</Text>
        <Text color={t.muted}>   saved </Text><Text color={t.ok}>${data.savedTotal.toFixed(4)}</Text>
        <Text color={t.muted}>   req </Text><Text>{data.requests}</Text>
        <Text color={t.muted}>   cache </Text><Text color={t.accent}>{Math.round(data.cacheHitRate * 100)}%</Text>
        <Text color={t.muted}>   tok </Text><Text>{data.tokensTotal}</Text>
        <Text color={t.muted}>   </Text>
        <Spark series={data.savingsSeries} ascii={ascii} plainColor={plainColor} />
      </Box>
      <Box flexDirection="row">
        <Box width="56%" marginRight={1}>
          <Panel title="Recent requests" ascii={ascii} plainColor={plainColor}>
            {recent.length === 0 ? (
              <Text color={t.muted}>no requests yet</Text>
            ) : (
              recent.map((r, i) => (
                <Box key={i}>
                  <Text color={r.status === 'ok' ? t.ok : t.bad}>{g.bullet} </Text>
                  <Text>{r.model.padEnd(22).slice(0, 22)}</Text>
                  <Text color={t.muted}> {String(r.latencyMs).padStart(5)}ms </Text>
                  <Text color={t.muted}>{String(r.tokens).padStart(6)}tok </Text>
                  <Text color={t.accent}>{r.cache ?? ''}</Text>
                </Box>
              ))
            )}
          </Panel>
        </Box>
        <Box width="42%">
          <Panel title={`Optimizations ${activeCount}/${data.layers.length}`} tone="ok" ascii={ascii} plainColor={plainColor}>
            {data.layers.slice(0, 12).map((l, i) => (
              <Box key={i}>
                <Text color={l.active ? t.ok : t.muted}>{l.active ? g.filled : g.empty} </Text>
                <Text color={l.active ? undefined : t.muted}>{l.label}</Text>
              </Box>
            ))}
          </Panel>
        </Box>
      </Box>
      <Box marginTop={1}>
        <Text color={t.muted}>providers {data.providers} · models {data.models} · refresh #{tick}    </Text>
        <Text color={t.accent}>q</Text>
        <Text color={t.muted}> quit</Text>
      </Box>
    </Box>
  )
}
