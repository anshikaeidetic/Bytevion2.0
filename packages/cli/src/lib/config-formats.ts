// Read/write the small config files Byte wires into coding tools. JSON is native; TOML
// (Codex/gptme) and YAML (Continue/Goose/aider/mods/aichat) are deliberately tiny subsets:
// nested maps of scalars (+ lists for YAML). Anything they can't faithfully round-trip throws,
// so the caller falls back to printing manual steps instead of clobbering a config it doesn't
// fully understand.
//
// Codex's config.toml is patched by a STRUCTURE-PRESERVING surgical writer (patchCodexToml)
// that edits the raw text in place rather than parse → re-emit, so a user's comments, key
// ordering, arrays, and any TOML construct this tiny parser does not model are preserved
// verbatim. parseConfig keeps a round-trip safety guard (BYTE_TOML_LOSSY / BYTE_YAML_LOSSY) for
// the whole-file TOML/YAML writers: if a parse → re-stringify is not byte-stable the writer
// refuses, so the rewrite path falls back to manual instead of corrupting the file.
export type SettingsFormat = 'json' | 'toml' | 'yaml'

// Thrown by parseConfig('toml', ...) when a parse → re-stringify would not reproduce the
// original text (a post-section root key the parser would misfile, an array/inline-table the
// emitter cannot represent, etc.). renderConfig catches it and surfaces manual steps.
export const BYTE_TOML_LOSSY = 'BYTE_TOML_LOSSY'

// The YAML twin of BYTE_TOML_LOSSY: thrown by parseConfig('yaml', ...) when a parse →
// re-stringify is not byte-stable (a comment, anchor, flow-style map/list, multi-doc, block
// scalar, or any construct this tiny subset does not model). The caller prints manual steps
// rather than rewrite a YAML file it cannot reproduce faithfully.
export const BYTE_YAML_LOSSY = 'BYTE_YAML_LOSSY'

// Sentinel returned by patchCodexToml when the existing file cannot be patched unambiguously
// (e.g. a [model_providers] parent table, or an existing byte table whose end can't be
// bounded). The caller prints the manual steps it already supports instead of writing.
export const BYTE_TOML_UNPATCHABLE = 'BYTE_TOML_UNPATCHABLE'

export function parseConfig(format: SettingsFormat, text: string): any {
  if (format === 'toml') return parseTomlGuarded(text)
  if (format === 'yaml') return parseYamlGuarded(text)
  return parseJsonc(text)
}

// JSONC-tolerant parse for the JSON branch (opencode/Zed officially allow comments + trailing
// commas in their settings files). We strip `//` line comments, `/* ... */` block comments, and
// a trailing comma before a `}`/`]` - but only OUTSIDE string literals, so a URL like
// `https://x` or a value that itself contains `//` or a comma is never mangled. Falls back to a
// strict parse on the empty/whitespace input. A genuinely malformed document still throws, so
// the caller (disconnect/integrate) prints manual steps rather than clobbering it.
export function parseJsonc(text: string): any {
  if (!text.trim()) return {}
  // Fast path: a clean JSON document parses as-is (never-worse: no chance of the stripper
  // touching exotic-but-valid JSON we already accept today).
  try {
    return JSON.parse(text)
  } catch {
    /* fall through to the tolerant strip */
  }
  return JSON.parse(stripJsonComments(text))
}

// Remove // and /* */ comments and trailing commas from a JSONC document without touching
// anything inside a string literal. A single forward scan tracks whether we are inside a
// string (and an escape) so `"https://"`, `"a, b"`, and `"/* not a comment */"` survive intact.
// Trailing-comma removal is done in the SAME scan, string-aware: a `,` inside a string value
// (e.g. `"a,}"`) is never mistaken for a structural trailing comma because, at a structural
// `}`/`]`, the preceding emitted char is the string's closing quote, not the in-string comma.
function stripJsonComments(text: string): string {
  let out = ''
  let inString = false
  let escaped = false
  let inLine = false
  let inBlock = false
  // Before emitting a structural close bracket, drop a just-emitted trailing comma (and the
  // whitespace between them). Safe because a string always ends with `"` in `out`.
  const dropTrailingComma = (): void => {
    let end = out.length
    while (end > 0 && /\s/.test(out[end - 1])) end--
    if (end > 0 && out[end - 1] === ',') out = out.slice(0, end - 1) + out.slice(end)
  }
  for (let i = 0; i < text.length; i++) {
    const ch = text[i]
    const next = text[i + 1]
    if (inLine) {
      if (ch === '\n') {
        inLine = false
        out += ch
      }
      continue
    }
    if (inBlock) {
      if (ch === '*' && next === '/') {
        inBlock = false
        i++
      }
      continue
    }
    if (inString) {
      out += ch
      if (escaped) escaped = false
      else if (ch === '\\') escaped = true
      else if (ch === '"') inString = false
      continue
    }
    if (ch === '"') {
      inString = true
      out += ch
      continue
    }
    if (ch === '/' && next === '/') {
      inLine = true
      i++
      continue
    }
    if (ch === '/' && next === '*') {
      inBlock = true
      i++
      continue
    }
    if (ch === '}' || ch === ']') dropTrailingComma()
    out += ch
  }
  return out
}

export function stringifyConfig(format: SettingsFormat, value: any): string {
  if (format === 'toml') return stringifyToml(value)
  if (format === 'yaml') return stringifyYaml(value)
  return `${JSON.stringify(value, null, 2)}\n`
}

function parseTomlValue(raw: string): string | number | boolean {
  const v = raw.trim()
  // A basic (double-quoted) string carries the escapes tomlString emits, so decode them back to
  // the original character. A literal (single-quoted) string is verbatim - no escape decoding.
  if (v.startsWith('"') && v.endsWith('"') && v.length >= 2) return decodeTomlBasic(v.slice(1, -1))
  if (v.startsWith("'") && v.endsWith("'") && v.length >= 2) return v.slice(1, -1)
  if (v === 'true') return true
  if (v === 'false') return false
  if (/^-?\d+$/.test(v)) return Number(v)
  if (/^-?\d*\.\d+$/.test(v)) return Number(v)
  if (v.startsWith('[') || v.startsWith('{')) throw new Error('BYTE_TOML_UNSUPPORTED')
  return v
}

// Decode the escapes tomlString emits inside a basic string: \b \t \n \f \r \" \\ and \uXXXX
// (the C0/DEL catch-all). Inverse of tomlString so a value containing a control character
// round-trips byte-stably through parse → re-emit (the lossy guard depends on this symmetry).
function decodeTomlBasic(s: string): string {
  return s.replace(/\\(u[0-9a-fA-F]{4}|[btnfr"\\])/g, (_m, esc: string) => {
    switch (esc[0]) {
      case 'b':
        return '\b'
      case 't':
        return '\t'
      case 'n':
        return '\n'
      case 'f':
        return '\f'
      case 'r':
        return '\r'
      case '"':
        return '"'
      case '\\':
        return '\\'
      case 'u':
        return String.fromCharCode(parseInt(esc.slice(1), 16))
      default:
        return esc
    }
  })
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

// True when re-emitting `parsed` reproduces the original `text` modulo trailing whitespace,
// blank lines, AND whole-line comments. A file whose ONLY differences from the canonical
// re-emit are comments/blank lines is safe to rewrite (the structural content round-trips),
// so we accept it and the tool gets wired/unwired - the prior `.byte-bak` snapshot preserves
// the original (comments included). A richer construct the parser can't reproduce still drifts
// the structural comparison and trips the lossy guard, so we never clobber those.
function isLosslessToml(text: string, parsed: any): boolean {
  const reemitted = stringifyToml(parsed)
  // Compare structure only on BOTH sides: strip whole-line comments and blank lines. The
  // re-emit never has comments, and the canonical re-emit's separator blank lines line up with
  // the original's blanks only after both are stripped, so this stays exact for a clean file
  // while tolerating comment/blank-only differences.
  return normalizeToml(reemitted, true) === normalizeToml(text, true)
}

// Normalize for comparison: strip trailing whitespace and trailing blank lines. With
// `dropComments`, also drop whole-line comments (a line whose first non-space char is `#`) and
// any line that becomes blank, so the structural comparison ignores comment-only differences.
function normalizeToml(text: string, dropComments = false): string {
  let lines = text.split(/\r?\n/).map((l) => l.replace(/\s+$/, ''))
  if (dropComments) lines = lines.filter((l) => l.trim() !== '' && !l.trimStart().startsWith('#'))
  return lines.join('\n').replace(/\n+$/, '')
}

function formatTomlValue(value: any): string {
  if (typeof value === 'boolean') return value ? 'true' : 'false'
  if (typeof value === 'number') return String(value)
  return tomlString(String(value))
}

// Emit a TOML basic string. We escape backslash and quote AND the control characters TOML
// forbids inside a basic string (\b \t \n \f \r) plus any remaining C0 control as a \uXXXX
// escape. Without this, a newline (or tab/CR) in a value - e.g. a crafted --model - would be
// written raw inside the quotes and the next line would re-parse as a spurious root assignment,
// corrupting the file. Backslash MUST be escaped first so the escapes we add are not doubled.
function tomlString(value: string): string {
  const escaped = value
    .replace(/\\/g, '\\\\')
    .replace(/"/g, '\\"')
    .replace(/\x08/g, '\\b')
    .replace(/\t/g, '\\t')
    .replace(/\n/g, '\\n')
    .replace(/\f/g, '\\f')
    .replace(/\r/g, '\\r')
    // Any other C0 control (U+0000-U+001F) or DEL (U+007F) becomes a TOML basic-string
    // unicode escape. The named controls above are already gone, so only the rest match.
    // eslint-disable-next-line no-control-regex
    .replace(/[\x00-\x1f\x7f]/g, (c) => `\\u${c.charCodeAt(0).toString(16).padStart(4, '0')}`)
  return `"${escaped}"`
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
// Minimal YAML subset (Continue/Goose/aider/mods/aichat). Block style only: nested mappings
// at a fixed 2-space indent, scalar values (string/number/boolean/null), and block lists of
// scalars or of mappings. Flow style ({}, []), anchors, comments, multi-doc, block scalars,
// and tags are intentionally NOT modeled; a file using any of them trips the lossy guard so
// the writer refuses rather than clobber. Mirrors the TOML lossy-guard contract exactly.
// ---------------------------------------------------------------------------------------

const YAML_INDENT = '  '

// A scalar is rendered plain when it is unambiguous; otherwise it is double-quoted. We quote
// only what genuinely needs it so common values (model ids like `gpt-4o`, hyphenated aliases)
// stay readable while the round-trip stays exact: anything that could be mis-read as a
// number/bool/null, that begins with a YAML indicator, that embeds a flow/comment/colon
// construct, or that has surrounding whitespace.
function needsYamlQuote(s: string): boolean {
  if (s === '') return true
  if (s !== s.trim()) return true
  if (/^(true|false|null|~|yes|no|on|off)$/i.test(s)) return true
  if (/^[-+]?\d+(\.\d+)?([eE][-+]?\d+)?$/.test(s)) return true // looks numeric
  if (/^[-+]?\.(inf|nan)$/i.test(s)) return true
  // A leading YAML indicator character makes a plain scalar ambiguous with a list item, an
  // anchor/alias/tag, a flow collection, a directive, a quote, or a block scalar.
  if (/^[-?:,[\]{}#&*!|>'"%@`]/.test(s)) return true
  // ": " (key/value sep) or " #" (comment) anywhere, or a trailing colon, would re-parse wrong.
  if (/:(\s|$)/.test(s) || /\s#/.test(s)) return true
  // Control / structural whitespace inside the value.
  if (/[\t\r\n]/.test(s)) return true
  return false
}

function formatYamlScalar(value: any): string {
  if (value === null || value === undefined) return 'null'
  if (typeof value === 'boolean') return value ? 'true' : 'false'
  if (typeof value === 'number') return Number.isFinite(value) ? String(value) : String(value)
  const s = String(value)
  return needsYamlQuote(s) ? `"${s.replace(/\\/g, '\\\\').replace(/"/g, '\\"')}"` : s
}

function isPlainObject(v: any): boolean {
  return Boolean(v) && typeof v === 'object' && !Array.isArray(v)
}

// Emit a mapping/array at the given indent depth, returning the block's lines. Empty maps emit
// `{}` and empty arrays `[]` inline at the key so the structure survives a round-trip.
function emitYamlBlock(value: any, depth: number): string[] {
  const pad = YAML_INDENT.repeat(depth)
  const lines: string[] = []
  if (Array.isArray(value)) {
    for (const item of value) {
      if (isPlainObject(item)) {
        // A list item that is a mapping: the first key sits on the `- ` line, the rest are
        // indented one level deeper so the item's keys align under it.
        const entries = Object.entries(item)
        if (entries.length === 0) {
          lines.push(`${pad}- {}`)
          continue
        }
        entries.forEach(([k, v], i) => {
          const prefix = i === 0 ? `${pad}- ` : `${pad}${YAML_INDENT}`
          if (isPlainObject(v) || Array.isArray(v)) {
            const child = emitYamlBlock(v, 0)
            if (child.length === 0) {
              lines.push(`${prefix}${k}: ${Array.isArray(v) ? '[]' : '{}'}`)
            } else {
              lines.push(`${prefix}${k}:`)
              const childPad = `${pad}${YAML_INDENT}${YAML_INDENT}`
              for (const c of child) lines.push(`${childPad}${c}`)
            }
          } else {
            lines.push(`${prefix}${k}: ${formatYamlScalar(v)}`)
          }
        })
      } else if (Array.isArray(item)) {
        // A nested list under a list item is beyond this subset; signal lossy.
        throw new Error(BYTE_YAML_LOSSY)
      } else {
        lines.push(`${pad}- ${formatYamlScalar(item)}`)
      }
    }
    return lines
  }
  // Mapping.
  for (const [key, v] of Object.entries(value as Record<string, any>)) {
    if (isPlainObject(v)) {
      const child = emitYamlBlock(v, depth + 1)
      if (child.length === 0) lines.push(`${pad}${key}: {}`)
      else {
        lines.push(`${pad}${key}:`)
        lines.push(...child)
      }
    } else if (Array.isArray(v)) {
      if (v.length === 0) lines.push(`${pad}${key}: []`)
      else {
        lines.push(`${pad}${key}:`)
        // Block lists sit at the SAME indent as their key (standard YAML); items carry `- `.
        lines.push(...emitYamlBlock(v, depth))
      }
    } else {
      lines.push(`${pad}${key}: ${formatYamlScalar(v)}`)
    }
  }
  return lines
}

function stringifyYaml(value: any): string {
  if (value === null || value === undefined) return 'null\n'
  if (!isPlainObject(value) && !Array.isArray(value)) return `${formatYamlScalar(value)}\n`
  const lines = emitYamlBlock(value, 0)
  return lines.length ? `${lines.join('\n')}\n` : '{}\n'
}

// Parse a single scalar token to its JS value, inverse of formatYamlScalar.
function parseYamlScalar(raw: string): string | number | boolean | null {
  const v = raw.trim()
  if (v === '' || v === '~' || v.toLowerCase() === 'null') return null
  if (v === 'true') return true
  if (v === 'false') return false
  if ((v.startsWith('"') && v.endsWith('"') && v.length >= 2)) {
    return v.slice(1, -1).replace(/\\"/g, '"').replace(/\\\\/g, '\\')
  }
  if (v.startsWith("'") && v.endsWith("'") && v.length >= 2) return v.slice(1, -1).replace(/''/g, "'")
  if (/^[-+]?\d+$/.test(v)) return Number(v)
  if (/^[-+]?\d*\.\d+([eE][-+]?\d+)?$/.test(v) || /^[-+]?\d+[eE][-+]?\d+$/.test(v)) return Number(v)
  // Flow collections are out of subset.
  if (v.startsWith('[') || v.startsWith('{')) {
    if (v === '[]') return [] as any
    if (v === '{}') return {} as any
    throw new Error(BYTE_YAML_LOSSY)
  }
  return v
}

interface YamlLine {
  indent: number
  isItem: boolean // begins with "- "
  text: string // remainder after stripping indent and an optional leading "- "
}

// Tokenize into structurally meaningful lines, refusing anything outside the subset early
// (document markers, block scalars, tabs-as-indent, anchors/tags). Whole-line comments
// (`# ...`) and blank lines are SKIPPED so a commented config still tokenizes and can be
// wired/unwired; the round-trip guard then compares structure only (comments ignored), and
// `integrate --write` snapshots the original file (comments included) to a `.byte-bak` first.
// An INLINE comment (` #` after content) is still refused: this tiny subset would otherwise
// fold it into the scalar value, and a `#` inside an unquoted value cannot be told apart from
// a real comment without a full YAML lexer - so we leave such files to the manual path.
function tokenizeYaml(text: string): YamlLine[] {
  const out: YamlLine[] = []
  for (const rawLine of text.split(/\r?\n/)) {
    if (rawLine.trim() === '') continue
    if (/^\s*#/.test(rawLine)) continue // whole-line comment: skip (preserved via the .byte-bak)
    if (/\s#/.test(rawLine)) throw new Error(BYTE_YAML_LOSSY) // inline comment: not safely modeled
    if (/^---|^\.\.\./.test(rawLine.trim())) throw new Error(BYTE_YAML_LOSSY) // multi-doc
    if (/\t/.test(rawLine.replace(/[^\t].*$/, ''))) throw new Error(BYTE_YAML_LOSSY) // tab indent
    if (/[&*!]|[|>][-+]?\s*$/.test(rawLine)) throw new Error(BYTE_YAML_LOSSY) // anchors/tags/block scalars
    const indentMatch = rawLine.match(/^( *)/)
    const indent = indentMatch ? indentMatch[1].length : 0
    let rest = rawLine.slice(indent)
    let isItem = false
    if (rest === '-' || rest.startsWith('- ')) {
      isItem = true
      rest = rest === '-' ? '' : rest.slice(2)
    }
    out.push({ indent, isItem, text: rest })
  }
  return out
}

// Recursive-descent parse of the tokenized lines. `lines[i].indent` defines block nesting at a
// fixed 2-space step; mixed/odd indentation that this subset cannot reproduce throws lossy.
function parseYamlBlock(lines: YamlLine[], start: number, indent: number): { value: any; next: number } {
  // A block list when the first line at this indent is a list item.
  if (start < lines.length && lines[start].indent === indent && lines[start].isItem) {
    const arr: any[] = []
    let i = start
    while (i < lines.length && lines[i].indent === indent && lines[i].isItem) {
      const line = lines[i]
      if (line.text === '') {
        // `-` with the item body on following deeper lines (a nested map/list under the item).
        const inner = parseYamlBlock(lines, i + 1, indent + 2)
        arr.push(inner.value)
        i = inner.next
      } else if (isInlineKey(line.text)) {
        // `- key: value` (+ possibly more keys/blocks indented under the item at indent+2).
        const { key, value, hasValue } = splitInlineKey(line.text)
        const map: Record<string, any> = {}
        let j = i + 1
        if (!hasValue) {
          const child = parseYamlBlock(lines, j, indent + 4)
          map[key] = child.value
          j = child.next
        } else {
          map[key] = value
        }
        // Continuation keys of the same list item sit at indent+2 (aligned under the first key).
        while (j < lines.length && lines[j].indent === indent + 2 && !lines[j].isItem) {
          const k = splitInlineKey(lines[j].text)
          if (!k.hasValue) {
            const child = parseYamlBlock(lines, j + 1, indent + 4)
            map[k.key] = child.value
            j = child.next
          } else {
            map[k.key] = k.value
            j += 1
          }
        }
        arr.push(map)
        i = j
      } else {
        arr.push(parseYamlScalar(line.text))
        i += 1
      }
    }
    return { value: arr, next: i }
  }

  // Otherwise a mapping at this indent.
  const map: Record<string, any> = {}
  let i = start
  while (i < lines.length && lines[i].indent === indent && !lines[i].isItem) {
    const { key, value, hasValue } = splitInlineKey(lines[i].text)
    if (hasValue) {
      map[key] = value
      i += 1
    } else {
      // The value is the deeper block (a map, or a list which sits at the SAME indent as its
      // key in standard block YAML, so probe both indent and indent+2).
      const childIndent = i + 1 < lines.length && lines[i + 1].isItem && lines[i + 1].indent === indent ? indent : indent + 2
      const child = parseYamlBlock(lines, i + 1, childIndent)
      map[key] = child.value
      i = child.next
    }
  }
  return { value: map, next: i }
}

function isInlineKey(text: string): boolean {
  return /^[^:\s][^:]*:(\s|$)/.test(text) || /^"[^"]*":/.test(text) || /^'[^']*':/.test(text)
}

function splitInlineKey(text: string): { key: string; value: any; hasValue: boolean } {
  const idx = text.indexOf(':')
  if (idx === -1) throw new Error(BYTE_YAML_LOSSY)
  let key = text.slice(0, idx).trim()
  if ((key.startsWith('"') && key.endsWith('"')) || (key.startsWith("'") && key.endsWith("'"))) key = key.slice(1, -1)
  const rhs = text.slice(idx + 1).trim()
  if (rhs === '') return { key, value: undefined, hasValue: false }
  return { key, value: parseYamlScalar(rhs), hasValue: true }
}

function parseYaml(text: string): any {
  const lines = tokenizeYaml(text)
  if (lines.length === 0) return {}
  const baseIndent = lines[0].indent
  if (baseIndent !== 0) throw new Error(BYTE_YAML_LOSSY) // a non-zero root indent is not our shape
  const { value, next } = parseYamlBlock(lines, 0, 0)
  if (next !== lines.length) throw new Error(BYTE_YAML_LOSSY) // dangling lines we could not place
  return value
}

// Parse YAML, then assert the parse → re-stringify is byte-stable (modulo trailing blank
// lines AND whole-line comments). If the only differences are comments/blanks the structural
// content round-trips and the file is safe to rewrite (the caller keeps a `.byte-bak` of the
// original first); a richer construct still drifts the comparison and trips BYTE_YAML_LOSSY,
// so the caller prints manual steps rather than clobber a file it cannot reproduce.
function parseYamlGuarded(text: string): any {
  if (text.trim() === '') return {}
  const parsed = parseYaml(text)
  // Structure-only comparison on BOTH sides (comments + blank lines stripped), matching the
  // TOML guard: exact for a clean file, tolerant of comment/blank-only differences.
  if (normalizeToml(stringifyYaml(parsed), true) !== normalizeToml(text, true)) throw new Error(BYTE_YAML_LOSSY)
  return parsed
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
// Matches a root assignment `key = ...` (not a table header, not a comment).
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

// Second-chance writer for files the surgical patcher refuses (typically a [model_providers]
// parent table making in-place insertion ambiguous). Appending the [model_providers.byte]
// subtable at EOF and setting the two root keys in the root region (above the first section)
// are both always-valid TOML, so the user's file survives byte-for-byte everywhere else.
// Still refuses when a byte table already exists - duplicating it would corrupt the file.
export function appendCodexToml(rawText: string, input: CodexPatchInput): CodexPatchResult | typeof BYTE_TOML_UNPATCHABLE {
  const eol = rawText.includes('\r\n') ? '\r\n' : '\n'
  const lines = rawText.length ? rawText.split(/\r?\n/) : []
  for (const line of lines) {
    const m = line.match(SECTION_RE)
    if (m && m[1].split('.').map((p) => p.trim()).join('.') === 'model_providers.byte') return BYTE_TOML_UNPATCHABLE
  }
  const { lines: bodyLines, baseUrl } = byteTableBody(input)
  let firstSectionIdx = lines.findIndex(isSectionHeader)
  if (firstSectionIdx === -1) firstSectionIdx = lines.length
  const head = lines.slice(0, firstSectionIdx)
  const tail = lines.slice(firstSectionIdx)
  const setRoot = (name: string, value: string) => {
    const idx = head.findIndex((l) => l.match(ASSIGN_RE)?.[2] === name)
    const line = `${name} = ${tomlString(value)}`
    if (idx === -1) head.push(line)
    else head[idx] = line
  }
  setRoot('model_provider', 'byte')
  setRoot('model', input.alias)
  const merged = [...head, ...tail]
  while (merged.length && merged[merged.length - 1].trim() === '') merged.pop()
  merged.push('', '[model_providers.byte]', ...bodyLines)
  return { text: merged.join(eol) + eol, parsed: makeParsed(input, baseUrl) }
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
