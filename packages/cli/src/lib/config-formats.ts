// Read/write the small config files Byte wires into coding tools. JSON is native; TOML
// (Codex/gptme) is a deliberately tiny subset: top-level scalars + [section]/[a.b] tables of
// scalars. Anything it can't faithfully round-trip throws, so the caller falls back to
// printing manual steps instead of clobbering a config it doesn't fully understand.
//
// Codex's config.toml is patched by a STRUCTURE-PRESERVING surgical writer (patchCodexToml)
// that edits the raw text in place rather than parse → re-emit, so a user's comments, key
// ordering, arrays, and any TOML construct this tiny parser does not model are preserved
// verbatim. parseConfig keeps a round-trip safety guard (BYTE_TOML_LOSSY) for the remaining
// whole-file TOML writers (gptme): if a parse → re-stringify is not byte-stable the writer
// refuses, so the legacy rewrite path falls back to manual instead of corrupting the file.
export type SettingsFormat = 'json' | 'toml'

// Thrown by parseConfig('toml', …) when a parse → re-stringify would not reproduce the
// original text (a post-section root key the parser would misfile, an array/inline-table the
// emitter cannot represent, etc.). renderConfig catches it and surfaces manual steps.
export const BYTE_TOML_LOSSY = 'BYTE_TOML_LOSSY'

// Sentinel returned by patchCodexToml when the existing file cannot be patched unambiguously
// (e.g. a [model_providers] parent table, or an existing byte table whose end can't be
// bounded). The caller prints the manual steps it already supports instead of writing.
export const BYTE_TOML_UNPATCHABLE = 'BYTE_TOML_UNPATCHABLE'

export function parseConfig(format: SettingsFormat, text: string): any {
  if (format === 'toml') return parseTomlGuarded(text)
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

// Parse TOML, then assert the parse → re-stringify is byte-stable (ignoring trailing
// whitespace). If it is not, this tiny subset would silently lose or relocate data, so we
// throw BYTE_TOML_LOSSY and the caller prints manual steps rather than write a clobbered
// file. A genuine parse failure (unsupported value, no `=`) propagates as before.
function parseTomlGuarded(text: string): any {
  const parsed = parseToml(text)
  if (!isLosslessToml(text, parsed)) throw new Error(BYTE_TOML_LOSSY)
  return parsed
}

// True when re-emitting `parsed` reproduces the original `text` modulo trailing blank lines.
// Comments are stripped by the parser, so a file with comments is (correctly) reported lossy.
function isLosslessToml(text: string, parsed: any): boolean {
  const reemitted = stringifyToml(parsed)
  return normalizeToml(reemitted) === normalizeToml(text)
}

function normalizeToml(text: string): string {
  return text
    .split(/\r?\n/)
    .map((l) => l.replace(/\s+$/, ''))
    .join('\n')
    .replace(/\n+$/, '')
}

function formatTomlValue(value: any): string {
  if (typeof value === 'boolean') return value ? 'true' : 'false'
  if (typeof value === 'number') return String(value)
  return tomlString(String(value))
}

function tomlString(value: string): string {
  return `"${value.replace(/\\/g, '\\\\').replace(/"/g, '\\"')}"`
}

function stringifyToml(obj: any): string {
  const scalars: string[] = []
  const tables: string[] = []
  const emitTable = (path: string, table: Record<string, any>): void => {
    const scalarLines: string[] = []
    const nested: Array<[string, any]> = []
    for (const [key, value] of Object.entries(table)) {
      if (value && typeof value === 'object' && !Array.isArray(value)) nested.push([key, value])
      else scalarLines.push(`${key} = ${formatTomlValue(value)}`)
    }
    // Emit this table's header only when it carries scalar keys, or is a genuinely empty
    // leaf (no nested tables). A parent that holds ONLY sub-tables (e.g. model_providers ⊃
    // model_providers.byte) needs no header of its own in TOML, and emitting an empty
    // `[parent]` line would make a parse → re-stringify drift (tripping the lossy guard).
    if (scalarLines.length || nested.length === 0) tables.push([`[${path}]`, ...scalarLines].join('\n'))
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

// ---------------------------------------------------------------------------------------
// Structure-preserving Codex config.toml patcher.
//
// Operates on the RAW existing text and only:
//   (a) injects/replaces the [model_providers.byte] table body, and
//   (b) sets the two root keys model_provider = "byte" and model = "<alias>".
// Everything else in the file is preserved byte-for-byte (comments, ordering, arrays,
// other tables, inline tables, anything). Returns BYTE_TOML_UNPATCHABLE when the file
// cannot be edited unambiguously, so the caller prints manual steps instead of clobbering.
// ---------------------------------------------------------------------------------------

export interface CodexPatchInput {
  baseUrl: string // gateway base, without the /v1 suffix
  alias: string
}

// The parsed view the verifier reads back (endpointFrom: model_providers.byte.base_url).
export interface CodexPatchResult {
  text: string
  parsed: {
    model_provider: string
    model: string
    model_providers: { byte: { name: string; base_url: string; wire_api: string; env_key: string } }
  }
}

const SECTION_RE = /^\s*\[([^\]]+)\]\s*$/
// Matches a root assignment `key = …` (not a table header, not a comment).
const ASSIGN_RE = /^(\s*)([A-Za-z0-9_-]+)(\s*)=(\s*)(.*)$/

function isSectionHeader(line: string): boolean {
  return SECTION_RE.test(line)
}

// Body lines of the [model_providers.byte] table, in a stable order. base_url carries the
// /v1 suffix Codex's openai-compatible client expects.
function byteTableBody(input: CodexPatchInput): { lines: string[]; baseUrl: string } {
  const baseUrl = `${input.baseUrl.replace(/\/+$/, '')}/v1`
  return {
    baseUrl,
    lines: [
      `name = ${tomlString('Byte')}`,
      `base_url = ${tomlString(baseUrl)}`,
      `wire_api = ${tomlString('chat')}`,
      `env_key = ${tomlString('BYTE_API_KEY')}`,
    ],
  }
}

function makeParsed(input: CodexPatchInput, baseUrl: string): CodexPatchResult['parsed'] {
  return {
    model_provider: 'byte',
    model: input.alias,
    model_providers: { byte: { name: 'Byte', base_url: baseUrl, wire_api: 'chat', env_key: 'BYTE_API_KEY' } },
  }
}

export function patchCodexToml(rawText: string, input: CodexPatchInput): CodexPatchResult | typeof BYTE_TOML_UNPATCHABLE {
  const eol = rawText.includes('\r\n') ? '\r\n' : '\n'
  const lines = rawText.length ? rawText.split(/\r?\n/) : []
  const { lines: bodyLines, baseUrl } = byteTableBody(input)

  // --- locate structure ---------------------------------------------------------------
  // Index of the first section header (root keys live above this); -1 when none.
  let firstSectionIdx = -1
  // The header line for [model_providers.byte], and the [model_providers] parent (ambiguous).
  let byteHeaderIdx = -1
  let parentProvidersIdx = -1
  for (let i = 0; i < lines.length; i++) {
    const m = lines[i].match(SECTION_RE)
    if (!m) continue
    if (firstSectionIdx === -1) firstSectionIdx = i
    const name = m[1].split('.').map((p) => p.trim()).join('.')
    if (name === 'model_providers.byte') {
      if (byteHeaderIdx !== -1) return BYTE_TOML_UNPATCHABLE // duplicate table: ambiguous
      byteHeaderIdx = i
    } else if (name === 'model_providers') {
      parentProvidersIdx = i
    }
  }

  // A [model_providers] parent table (dotted-key style providers) is a shape this surgical
  // writer does not model; refuse rather than guess where byte belongs.
  if (parentProvidersIdx !== -1) return BYTE_TOML_UNPATCHABLE

  let out = lines.slice()

  // --- (b) root keys: model_provider + model ------------------------------------------
  // Root keys are those that appear before the first section header. Replace in place when
  // present there; otherwise collect for insertion before the first section (or at EOF).
  const rootBound = firstSectionIdx === -1 ? out.length : firstSectionIdx
  const setRootKey = (key: string, value: string): void => {
    for (let i = 0; i < rootBound; i++) {
      const m = out[i].match(ASSIGN_RE)
      if (m && m[2] === key) {
        out[i] = `${m[1]}${key} = ${value}`
        return
      }
    }
    pendingRoot.push(`${key} = ${value}`)
  }
  const pendingRoot: string[] = []
  setRootKey('model_provider', tomlString('byte'))
  setRootKey('model', tomlString(input.alias))

  if (pendingRoot.length) {
    if (firstSectionIdx === -1) {
      // No sections: append the root keys (with a separating blank line if the file has
      // existing content that does not already end blank).
      if (out.length && out[out.length - 1].trim() !== '') out.push('')
      out.push(...pendingRoot)
    } else {
      // Insert before the first section header. firstSectionIdx may have shifted only if we
      // had edited above it, which setRootKey does in place, so the index is still valid.
      out.splice(firstSectionIdx, 0, ...pendingRoot)
      // The byte header (if any) sits at/after the first section, so shift its index.
      if (byteHeaderIdx >= firstSectionIdx) byteHeaderIdx += pendingRoot.length
    }
  }

  // --- (a) [model_providers.byte] table -----------------------------------------------
  if (byteHeaderIdx === -1) {
    // Absent: append the table at the end, preceded by a blank line if the file is non-empty
    // and does not already end with a blank line.
    if (out.length && out[out.length - 1].trim() !== '') out.push('')
    out.push('[model_providers.byte]', ...bodyLines)
  } else {
    // Present: replace only this table's BODY (the lines from just after its header up to the
    // next section header or EOF), preserving the header line and everything outside it.
    let end = out.length
    for (let i = byteHeaderIdx + 1; i < out.length; i++) {
      if (isSectionHeader(out[i])) {
        end = i
        break
      }
    }
    // Keep any trailing blank line that separated this table from the next, so spacing is
    // preserved. Find the last non-blank line of the body region.
    let lastContent = byteHeaderIdx
    for (let i = byteHeaderIdx + 1; i < end; i++) if (out[i].trim() !== '') lastContent = i
    const trailingBlanks = out.slice(lastContent + 1, end)
    out = [...out.slice(0, byteHeaderIdx + 1), ...bodyLines, ...trailingBlanks, ...out.slice(end)]
  }

  let text = out.join(eol)
  if (!text.endsWith(eol)) text += eol
  return { text, parsed: makeParsed(input, baseUrl) }
}
