import Table from 'cli-table3'

export function renderTable(head: string[], rows: Array<Array<string | number | null | undefined>>): string {
  const table = new Table({ head })
  for (const row of rows) {
    table.push(row.map((cell) => (cell === null || cell === undefined ? '' : String(cell))))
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
