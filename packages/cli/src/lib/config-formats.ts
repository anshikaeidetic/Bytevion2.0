// Read/write the small config files Byte wires into coding tools. JSON is native; TOML
// (Codex) is a deliberately tiny subset — top-level scalars + [section]/[a.b] tables of
// scalars. Anything it can't faithfully round-trip throws, so the caller falls back to
// printing manual steps instead of clobbering a config it doesn't fully understand.
export type SettingsFormat = 'json' | 'toml'

export function parseConfig(format: SettingsFormat, text: string): any {
  if (format === 'toml') return parseToml(text)
  return text.trim() ? JSON.parse(text) : {}
}

export function stringifyConfig(format: SettingsFormat, value: any): string {
  if (format === 'toml') return stringifyToml(value)
  return `${JSON.stringify(value, null, 2)}\n`
}

function parseTomlValue(raw: string): string | number | boolean {
  const v = raw.trim()
  if ((v.startsWith('"') && v.endsWith('"')) || (v.startsWith("'") && v.endsWith("'"))) return v.slice(1, -1)
  if (v === 'true') return true
  if (v === 'false') return false
  if (/^-?\d+$/.test(v)) return Number(v)
  if (/^-?\d*\.\d+$/.test(v)) return Number(v)
  if (v.startsWith('[') || v.startsWith('{')) throw new Error('BYTE_TOML_UNSUPPORTED')
  return v
}

function parseToml(text: string): any {
  const root: Record<string, any> = {}
  let current: Record<string, any> = root
  for (const line of text.split(/\r?\n/)) {
    const trimmed = line.trim()
    if (!trimmed || trimmed.startsWith('#')) continue
    const section = trimmed.match(/^\[([^\]]+)\]$/)
    if (section) {
      current = root
      for (const part of section[1].split('.').map((p) => p.trim())) {
        current[part] = current[part] && typeof current[part] === 'object' ? current[part] : {}
        current = current[part]
      }
      continue
    }
    const eq = trimmed.indexOf('=')
    if (eq === -1) throw new Error('BYTE_TOML_UNSUPPORTED')
    current[trimmed.slice(0, eq).trim()] = parseTomlValue(trimmed.slice(eq + 1))
  }
  return root
}

function formatTomlValue(value: any): string {
  if (typeof value === 'boolean') return value ? 'true' : 'false'
  if (typeof value === 'number') return String(value)
  return `"${String(value).replace(/\\/g, '\\\\').replace(/"/g, '\\"')}"`
}

function stringifyToml(obj: any): string {
  const scalars: string[] = []
  const tables: string[] = []
  const emitTable = (path: string, table: Record<string, any>): void => {
    const lines = [`[${path}]`]
    const nested: Array<[string, any]> = []
    for (const [key, value] of Object.entries(table)) {
      if (value && typeof value === 'object' && !Array.isArray(value)) nested.push([key, value])
      else lines.push(`${key} = ${formatTomlValue(value)}`)
    }
    tables.push(lines.join('\n'))
    for (const [key, value] of nested) emitTable(`${path}.${key}`, value)
  }
  for (const [key, value] of Object.entries(obj as Record<string, any>)) {
    if (value && typeof value === 'object' && !Array.isArray(value)) emitTable(key, value)
    else scalars.push(`${key} = ${formatTomlValue(value)}`)
  }
  const parts = [...scalars]
  if (scalars.length && tables.length) parts.push('')
  parts.push(...tables)
  return `${parts.join('\n')}\n`
}
