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

export function fmtUsd(value: unknown): string {
  const n = typeof value === 'number' ? value : Number(value)
  if (!Number.isFinite(n)) return '-'
  return `$${n.toFixed(n >= 1 ? 2 : 4)}`
}

export function pct(value: unknown): string {
  const n = typeof value === 'number' ? value : Number(value)
  if (!Number.isFinite(n)) return '-'
  const scaled = n <= 1 ? n * 100 : n
  return `${scaled.toFixed(1)}%`
}

// 1234 -> "1.2K", 1_500_000 -> "1.5M". Keeps small counts exact.
export function fmtNum(value: unknown): string {
  const n = typeof value === 'number' ? value : Number(value)
  if (!Number.isFinite(n)) return '-'
  const abs = Math.abs(n)
  if (abs >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`
  if (abs >= 1_000) return `${(n / 1_000).toFixed(1)}K`
  return String(Math.round(n))
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

// "2026-05-30" -> "May 30"; "2026-05-30T14:00:00Z" -> "May 30 14:00".
export function fmtBucket(value: unknown): string {
  if (typeof value !== 'string' || !value) return '-'
  const m = value.match(/^(\d{4})-(\d{2})-(\d{2})(?:T(\d{2}):)?/)
  if (!m) return value
  const mon = MONTHS[Number(m[2]) - 1] ?? m[2]
  const day = String(Number(m[3]))
  return m[4] ? `${mon} ${day} ${m[4]}:00` : `${mon} ${day}`
}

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
