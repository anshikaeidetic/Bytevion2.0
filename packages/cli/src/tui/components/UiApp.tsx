import { Box, Text, useApp, useInput } from 'ink'
import React from 'react'

import type { UiCheck, UiData, UiPorts, UiRequestRow } from '../contract.js'
import { glyphs, gradient, tones } from '../theme.js'
import { Panel } from './Panel.js'

const TABS = ['Overview', 'Requests', 'Providers', 'Health'] as const
type Tab = (typeof TABS)[number]

interface UiAppProps {
  data: UiData
  ports: UiPorts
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

function StatCard({ label, value, tone, plainColor }: { label: string; value: string; tone?: string; plainColor: boolean }): React.ReactElement {
  return (
    <Box flexDirection="column" marginRight={3}>
      <Text color={plainColor ? undefined : 'gray'}>{label}</Text>
      <Text bold color={plainColor ? undefined : tone}>{value}</Text>
    </Box>
  )
}

// Full-screen org dashboard: 4 tabs (Overview / Requests / Providers / Health). Requests
// live-tails on a 3s poll with arrow-key selection and an inline detail pane (the same
// rendering `bytevion inspect` prints). Keys: 1-4 or arrows for tabs, up/down + enter in
// Requests, r re-runs health, q quits.
export function UiApp({ data: initial, ports, ascii, plainColor, version, onDone }: UiAppProps): React.ReactElement {
  const { exit } = useApp()
  const t = tones(plainColor)
  const g = glyphs(ascii)
  const [data, setData] = React.useState<UiData>(initial)
  const [tab, setTab] = React.useState<Tab>('Overview')
  const [selected, setSelected] = React.useState(0)
  const [detail, setDetail] = React.useState<string[] | undefined>(undefined)
  const [checks, setChecks] = React.useState<UiCheck[]>(initial.checks)
  const [checking, setChecking] = React.useState(false)

  React.useEffect(() => {
    let alive = true
    const timer = setInterval(() => {
      ports
        .refreshSummary()
        .then((next) => {
          if (alive) setData((d) => ({ ...d, summary: next.summary, savingsSeries: next.savingsSeries, gateway: next.gateway }))
        })
        .catch(() => undefined)
      if (tab === 'Requests') {
        ports
          .refreshRequests()
          .then((rows) => {
            if (alive) setData((d) => ({ ...d, requests: rows }))
          })
          .catch(() => undefined)
      }
    }, 3000)
    return () => {
      alive = false
      clearInterval(timer)
    }
  }, [ports, tab])

  const runChecks = React.useCallback(() => {
    setChecking(true)
    ports
      .runChecks()
      .then((next) => {
        setChecks(next)
        setChecking(false)
      })
      .catch(() => setChecking(false))
  }, [ports])

  useInput((input, key) => {
    if (input === 'q' || (key.ctrl && input === 'c')) {
      onDone({ status: 'exit' })
      exit()
      return
    }
    if (key.escape) {
      if (detail) {
        setDetail(undefined)
        return
      }
      onDone({ status: 'exit' })
      exit()
      return
    }
    const index = ['1', '2', '3', '4'].indexOf(input)
    if (index >= 0) {
      setTab(TABS[index])
      setDetail(undefined)
      return
    }
    if (key.leftArrow || key.rightArrow) {
      const at = TABS.indexOf(tab)
      const next = key.rightArrow ? (at + 1) % TABS.length : (at + TABS.length - 1) % TABS.length
      setTab(TABS[next])
      setDetail(undefined)
      return
    }
    if (tab === 'Requests') {
      if (key.upArrow) setSelected((n) => Math.max(0, n - 1))
      if (key.downArrow) setSelected((n) => Math.min(Math.max(0, data.requests.length - 1), n + 1))
      if (key.return) {
        const row = data.requests[selected]
        if (row) ports.detailLines(row.id).then(setDetail).catch(() => setDetail(['detail unavailable']))
      }
    }
    if (tab === 'Health' && input === 'r' && !checking) runChecks()
  })

  const dot = data.gateway === 'healthy' ? t.ok : data.gateway === 'down' ? t.bad : t.muted
  const s = data.summary
  const servedPct = s.requests ? `${((s.served / s.requests) * 100).toFixed(1)}%` : '-'
  const discountedPct = s.requests ? `${((s.discounted / s.requests) * 100).toFixed(1)}%` : '-'

  return (
    <Box flexDirection="column" paddingX={1}>
      <Box>
        <Text color={t.brandMid} bold>{g.brand.join('')} bytevion ui</Text>
        <Text color={t.muted}> v{version}  </Text>
        <Text color={dot}>{g.filled} {data.gateway}</Text>
        <Text color={t.muted}>  {data.email ?? ''}{data.org ? ` (${data.org})` : ''}</Text>
      </Box>
      <Box marginBottom={1}>
        {TABS.map((name, i) => (
          <Text key={name} color={name === tab ? t.accent : t.muted} bold={name === tab}>
            {`  ${i + 1}:${name}`}
          </Text>
        ))}
      </Box>

      {tab === 'Overview' && (
        <Box flexDirection="column">
          <Box>
            <StatCard label="Requests" value={String(s.requests)} plainColor={plainColor} />
            <StatCard label="Served (cache)" value={`${s.served} (${servedPct})`} tone={t.ok} plainColor={plainColor} />
            <StatCard label="Discounted" value={`${s.discounted} (${discountedPct})`} tone={t.accent} plainColor={plainColor} />
            <StatCard label="Bill" value={`$${s.bill.toFixed(4)}`} plainColor={plainColor} />
            <StatCard label="Savings" value={`$${s.savings.toFixed(4)}`} tone={t.ok} plainColor={plainColor} />
            <StatCard label="Would have paid" value={`$${s.wouldHavePaid.toFixed(4)}`} plainColor={plainColor} />
          </Box>
          <Box marginTop={1}>
            <Text color={t.muted}>tokens {s.tokensIn + s.tokensOut}  {g.bullet} provider discounts ${s.discountUsd.toFixed(4)} (not Byte savings)  {g.bullet} context trimmed {s.contextTrimmed} tok</Text>
          </Box>
          <Box marginTop={1}>
            <Text color={t.muted}>savings trend  </Text>
            <Spark series={data.savingsSeries} ascii={ascii} plainColor={plainColor} />
          </Box>
        </Box>
      )}

      {tab === 'Requests' && !detail && (
        <Panel title="Live requests (3s)" ascii={ascii} plainColor={plainColor}>
          {data.requests.length === 0 ? (
            <Text color={t.muted}>no requests yet</Text>
          ) : (
            data.requests.slice(0, 14).map((r: UiRequestRow, i: number) => (
              <Box key={r.id}>
                <Text color={i === selected ? t.accent : undefined} bold={i === selected}>
                  {i === selected ? `${g.arrow} ` : '  '}
                  {r.id.padStart(6)} {r.when.padEnd(12).slice(0, 12)} {r.model.padEnd(20).slice(0, 20)} {r.status.padEnd(8).slice(0, 8)}
                  {String(r.latencyMs).padStart(6)}ms {String(r.tokens).padStart(7)}tok ${r.costUsd.toFixed(4)} {r.provenance}
                </Text>
              </Box>
            ))
          )}
        </Panel>
      )}

      {tab === 'Requests' && detail && (
        <Panel title="Request detail (esc to close)" ascii={ascii} plainColor={plainColor}>
          {detail.slice(0, 24).map((line, i) => (
            <Text key={i}>{line}</Text>
          ))}
        </Panel>
      )}

      {tab === 'Providers' && (
        <Panel title="Provider connections" ascii={ascii} plainColor={plainColor}>
          {data.providers.length === 0 ? (
            <Text color={t.muted}>no connections - run: bytevion connect</Text>
          ) : (
            data.providers.map((p, i) => (
              <Box key={i}>
                <Text color={p.status === 'ready' ? t.ok : t.muted}>{g.filled} </Text>
                <Text>{p.label.padEnd(28).slice(0, 28)}</Text>
                <Text color={t.muted}>{p.mode.padEnd(18).slice(0, 18)}</Text>
                <Text>{String(p.models).padStart(4)} models </Text>
                <Text color={t.muted}>{p.status}</Text>
              </Box>
            ))
          )}
        </Panel>
      )}

      {tab === 'Health' && (
        <Panel title={checking ? 'Health (running...)' : 'Health (r to re-run)'} ascii={ascii} plainColor={plainColor}>
          {checks.length === 0 ? (
            <Text color={t.muted}>press r to run the checks</Text>
          ) : (
            checks.map((c, i) => (
              <Box key={i}>
                <Text color={c.ok ? t.ok : t.bad}>{c.ok ? g.check : g.empty} </Text>
                <Text>{c.name.padEnd(28).slice(0, 28)}</Text>
                <Text color={t.muted}>{c.detail}</Text>
              </Box>
            ))
          )}
        </Panel>
      )}

      <Box marginTop={1}>
        <Text color={t.muted}>
          1-4 tabs  {g.bullet} arrows move  {tab === 'Requests' ? `${g.bullet} enter detail  ` : ''}{tab === 'Health' ? `${g.bullet} r re-run  ` : ''}{g.bullet} q quit
        </Text>
      </Box>
    </Box>
  )
}
