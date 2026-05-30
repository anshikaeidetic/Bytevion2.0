import { Box, Text, useInput } from 'ink'
import TextInput from 'ink-text-input'
import React from 'react'

import { glyphs, tones } from '../theme.js'

export interface PickItem {
  value: string
  label: string
  hint?: string
}

interface PickerProps {
  items: PickItem[]
  onSelect: (value: string) => void
  ascii: boolean
  plainColor: boolean
  initialValue?: string
  search?: boolean // enable type-to-search via a text input above the list
  searchLabel?: string
  pageSize?: number // max rows visible at once (the list windows around the cursor)
  isActive?: boolean // pause input handling while a parent is busy
}

// A keyboard-driven list: Up/Down (and j/k) move the cursor, Enter selects, with an optional
// type-to-filter box. Long lists window around the cursor so they never blow past the screen.
// The selected row shows the accent arrow + bold label; hints render dim and inline.
export function Picker({
  items,
  onSelect,
  ascii,
  plainColor,
  initialValue,
  search = false,
  searchLabel = 'Search',
  pageSize = 8,
  isActive = true,
}: PickerProps): React.ReactElement {
  const g = glyphs(ascii)
  const tone = tones(plainColor)
  const [query, setQuery] = React.useState('')

  const filtered = React.useMemo(() => {
    if (!query.trim()) return items
    const q = query.toLowerCase()
    return items.filter((it) => it.label.toLowerCase().includes(q) || it.value.toLowerCase().includes(q))
  }, [items, query])

  const startIdx = React.useMemo(() => {
    if (!initialValue) return 0
    const i = items.findIndex((it) => it.value === initialValue)
    return i >= 0 ? i : 0
  }, [items, initialValue])

  const [cursor, setCursor] = React.useState(startIdx)

  // Clamp the cursor whenever the filtered set shrinks under it.
  React.useEffect(() => {
    if (cursor > filtered.length - 1) setCursor(Math.max(0, filtered.length - 1))
  }, [filtered.length, cursor])

  useInput(
    (input, key) => {
      if (key.upArrow || input === 'k') {
        setCursor((c) => (c - 1 + filtered.length) % Math.max(1, filtered.length))
      } else if (key.downArrow || input === 'j') {
        setCursor((c) => (c + 1) % Math.max(1, filtered.length))
      } else if (key.return) {
        const picked = filtered[cursor]
        if (picked) onSelect(picked.value)
      }
    },
    { isActive: isActive && !search },
  )

  // With search on, the TextInput owns the keystrokes; Up/Down still need to move the cursor,
  // so a second handler runs only for the arrow keys while typing is active.
  useInput(
    (_input, key) => {
      if (key.upArrow) setCursor((c) => (c - 1 + filtered.length) % Math.max(1, filtered.length))
      else if (key.downArrow) setCursor((c) => (c + 1) % Math.max(1, filtered.length))
    },
    { isActive: isActive && search },
  )

  // Window the rows so the cursor stays visible without scrolling the whole terminal.
  const total = filtered.length
  const half = Math.floor(pageSize / 2)
  let from = Math.max(0, cursor - half)
  const to = Math.min(total, from + pageSize)
  from = Math.max(0, to - pageSize)
  const window = filtered.slice(from, to)

  return (
    <Box flexDirection="column">
      {search ? (
        <Box flexDirection="row" marginBottom={1}>
          <Text color={tone.accent}>{g.arrow} </Text>
          <Text color={tone.muted}>{searchLabel}: </Text>
          <TextInput
            value={query}
            onChange={setQuery}
            placeholder="type to filter"
            onSubmit={() => {
              const picked = filtered[cursor]
              if (picked) onSelect(picked.value)
            }}
          />
        </Box>
      ) : null}

      {from > 0 ? <Text color={tone.muted}>{`  ${g.bullet} ${from} more above`}</Text> : null}

      {window.map((it, i) => {
        const idx = from + i
        const focused = idx === cursor
        return (
          <Box key={it.value} flexDirection="row">
            <Text color={focused ? tone.accent : undefined}>{focused ? g.arrow : ' '}</Text>
            <Text> </Text>
            <Text bold={focused} color={focused ? tone.accent : undefined}>
              {it.label}
            </Text>
            {it.hint ? <Text color={tone.muted}>{`  ${it.hint}`}</Text> : null}
          </Box>
        )
      })}

      {to < total ? <Text color={tone.muted}>{`  ${g.bullet} ${total - to} more below`}</Text> : null}
      {total === 0 ? <Text color={tone.muted}>  no matches</Text> : null}
    </Box>
  )
}
