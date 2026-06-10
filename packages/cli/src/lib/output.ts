import Table from 'cli-table3'

// True when output should drop the box-drawing table for a machine/legacy-friendly plain
// rendering: NO_COLOR or BYTE_PLAIN set, or stdout is not a TTY (piped/redirected). Pipes are
// the common case `keys list | grep …` / `> file`, where a TSV is far easier to consume than
// the unicode-bordered grid. Mirrors the plain-mode gate used by the banner/sparkline.
function plainOutput(): boolean {
  return Boolean(process.env.NO_COLOR) || process.env.BYTE_PLAIN === '1' || !process.stdout.isTTY
}

// One cell, stringified for any renderer: null/undefined collapse to ''.
function cellText(cell: string | number | null | undefined): string {
  return cell === null || cell === undefined ? '' : String(cell)
}

// Tab-separated header + rows. Tabs/newlines inside a cell are flattened to spaces so a single
// record never spills across lines or columns when piped into awk/cut/grep.
function renderTsv(head: string[], rows: Array<Array<string | number | null | undefined>>): string {
  const sanitize = (s: string): string => s.replace(/[\t\r\n]+/g, ' ')
  const lines = [head.map(sanitize).join('\t')]
  for (const row of rows) lines.push(row.map((c) => sanitize(cellText(c))).join('\t'))
  return lines.join('\n')
}

// Render a table. In an interactive, colour-capable terminal this is the cli-table3 grid as
// before; under NO_COLOR / BYTE_PLAIN / a non-TTY stdout it falls back to a tab-separated
// layout that pipes and greps cleanly. Pass `plain` explicitly to force one mode in a test
// or a caller that already knows its context.
export function renderTable(
  head: string[],
  rows: Array<Array<string | number | null | undefined>>,
  plain: boolean = plainOutput(),
): string {
  if (plain) return renderTsv(head, rows)
  const table = new Table({ head })
  for (const row of rows) {
    table.push(row.map(cellText))
  }
  return table.toString()
}

export function maskKey(value: string | undefined): string {
  if (!value) return ''
  if (value.length <= 12) return value
  return `${value.slice(0, 16)}...${value.slice(-4)}`
}

// THE one shared numeric coercer (moved from commands/bill, which re-exports it): coerce any
// JSON-ish value to a finite number, else the supplied fallback (default 0). The mirror of the
// existing `byte_cost_usd ?? cost_usd` shielding: an OLD server that never sends the new field,
// or a null/garbage value, still renders as the neutral default — never NaN / Infinity.
export function num(value: unknown, fallback = 0): number {
  if (typeof value === 'number') return Number.isFinite(value) ? value : fallback
  const n = Number(value)
  return Number.isFinite(n) ? n : fallback
}

// The smallest non-zero money value that still prints as a real number. Anything strictly
// between 0 and this (in either direction) is below the 4-decimal display floor and would
// render as a misleading "$0.0000" (a non-zero cost that looks free), so it is shown with the
// sub-cent sentinel instead. BV-071/BV-023.
const USD_DISPLAY_FLOOR = 0.0001

// THE one shared currency formatter (BV-059): every command renders money through this so the
// SAME value is identical across compare, requests, metrics, usage, dash, prove, plan, etc.
// dash.ts imports this by name; the signature is fixed (value: unknown) -> string.
//
//   - the sign is rendered BEFORE the '$' so a negative reads as "-$0.0001", never "$-0.0001"
//     (BV-023: the old "$-0.0000" / negative-zero display).
//   - a value >= 1 shows 2 decimals; below 1 shows 4 (micro-costs stay visible).
//   - exact zero is "$0.0000" (a real zero, not a sentinel).
//   - a non-zero magnitude below the 4-decimal floor renders "<$0.0001" (or "-<$0.0001"), so a
//     tiny-but-nonzero spend never collapses to a free-looking "$0.0000" (BV-071).
export function fmtUsd(value: unknown): string {
  const n = typeof value === 'number' ? value : Number(value)
  if (!Number.isFinite(n)) return '-'
  // Collapse a negative zero (-0) to a plain zero so it never renders a stray sign.
  if (n === 0) return '$0.0000'
  const neg = n < 0
  const abs = Math.abs(n)
  const sign = neg ? '-' : ''
  if (abs < USD_DISPLAY_FLOOR) return `${sign}<$0.0001`
  return `${sign}$${abs.toFixed(abs >= 1 ? 2 : 4)}`
}

// Scale a 0..1 RATIO to a percent (always ×100). Use this when the input is a fraction such as
// cached/total or a dominance pass-rate. BV-046: the old `pct()` guessed via an `n<=1` heuristic
// that was ambiguous for negatives (a -43% ratio of -0.43 vs an already-percent -43.3 both look
// "<=1"); the two explicit helpers remove the guess entirely.
export function pctFromRatio(value: unknown): string {
  const n = typeof value === 'number' ? value : Number(value)
  if (!Number.isFinite(n)) return '-'
  return `${(n * 100).toFixed(1)}%`
}

// Render an ALREADY-percent value (e.g. -43.3 -> "-43.3%") with no scaling. Use this when the
// backend hands back a percent, never a fraction. BV-046.
export function pctFromPercent(value: unknown): string {
  const n = typeof value === 'number' ? value : Number(value)
  if (!Number.isFinite(n)) return '-'
  return `${n.toFixed(1)}%`
}

// Back-compat shim retained for callers that still pass a 0..1 fraction (home/usage/stats feed
// cached/total and savings/raw ratios, which are bounded to [0,1] in practice). It now delegates
// to the explicit ratio formatter so the ambiguous ×100 heuristic is gone: a fraction is always
// scaled. Prefer pctFromRatio / pctFromPercent in new code. BV-046.
export function pct(value: unknown): string {
  return pctFromRatio(value)
}

// 1234 -> "1.2K", 1_500_000 -> "1.5M", 2.3e9 -> "2.3B", 4.1e12 -> "4.1T". Keeps small counts
// exact. BV-071: without the B/T tiers a huge count fell back to the M tier and printed an
// unreadable "1000000000000000.0M"; the tiers cap the magnitude shown.
export function fmtNum(value: unknown): string {
  const n = typeof value === 'number' ? value : Number(value)
  if (!Number.isFinite(n)) return '-'
  const abs = Math.abs(n)
  if (abs >= 1_000_000_000_000) return `${(n / 1_000_000_000_000).toFixed(1)}T`
  if (abs >= 1_000_000_000) return `${(n / 1_000_000_000).toFixed(1)}B`
  if (abs >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`
  if (abs >= 1_000) return `${(n / 1_000).toFixed(1)}K`
  return String(Math.round(n))
}

// "2026-05-30" -> "May 30"; "2026-05-30T14:37:00Z" -> "May 30 14:37 UTC".
//
// BV-064: the old slicer regex-pinned the minute to ":00" and ignored the timezone offset, so a
// 14:37+05:30 bucket mislabeled as "14:00". This parses with Date and formats in UTC, so the
// real minute is shown and the zone is explicit (every bucket reads in one defined zone, never a
// silent local offset). A date-only value keeps the "Mon DD" form (no time, no zone label).
export function fmtBucket(value: unknown): string {
  if (typeof value !== 'string' || !value) return '-'
  const dateOnly = /^\d{4}-\d{2}-\d{2}$/.test(value.trim())
  const d = new Date(value)
  if (Number.isNaN(d.getTime())) return value
  const mon = MONTHS_UTC[d.getUTCMonth()] ?? '-'
  const day = d.getUTCDate()
  if (dateOnly) return `${mon} ${day}`
  const hh = String(d.getUTCHours()).padStart(2, '0')
  const mm = String(d.getUTCMinutes()).padStart(2, '0')
  return `${mon} ${day} ${hh}:${mm} UTC`
}

const MONTHS_UTC = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

// Unicode block sparkline with an ASCII fallback for legacy terminals (NO_COLOR/conhost).
export function sparkline(values: number[], plain = false): string {
  const nums = values.map((v) => (Number.isFinite(v) ? v : 0))
  if (!nums.length) return ''
  const ramp = plain ? '.:-=+*#'.split('') : '▁▂▃▄▅▆▇█'.split('')
  const max = Math.max(...nums)
  const min = Math.min(...nums)
  const span = max - min || 1
  return nums
    .map((v) => {
      const idx = Math.round(((v - min) / span) * (ramp.length - 1))
      return ramp[Math.max(0, Math.min(ramp.length - 1, idx))]
    })
    .join('')
}
