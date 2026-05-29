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
