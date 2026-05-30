// Byte's terminal palette. The signature is a cyan→blue per-character gradient (no library
// does true gradients in a terminal, so we interpolate the RGB ramp ourselves and hand Ink a
// hex per glyph). Everything degrades cleanly: under plainColor the colors collapse to a
// single accent, under ascii the unicode glyph sets swap for 7-bit equivalents.

const A = [0x22, 0xd3, 0xee] // cyan-300  #22d3ee
const B = [0x3b, 0x82, 0xf6] // blue-500  #3b82f6

// Interpolate a single channel/color t∈[0,1] across the cyan→blue ramp → "#rrggbb".
export function hex(t: number): string {
  const clamped = t < 0 ? 0 : t > 1 ? 1 : t
  return (
    '#' +
    A.map((a, i) => Math.round(a + (B[i] - a) * clamped).toString(16).padStart(2, '0')).join('')
  )
}

// Spread N glyphs evenly across the gradient. A single glyph sits at the cyan end.
export function gradient(count: number): string[] {
  if (count <= 1) return [hex(0)]
  return Array.from({ length: count }, (_, i) => hex(i / (count - 1)))
}

export interface Glyphs {
  filled: string // a lit dot / on
  check: string // success tick
  empty: string // an unlit dot / off
  arrow: string // selection cursor
  bullet: string // list bullet
  border: 'round' | 'classic'
  spark: string[] // sparkline ramp, low→high
  brand: string[] // 3 chars: prompt-open, b, cursor
  divider: string
}

const UNICODE: Glyphs = {
  filled: '●',
  check: '✓',
  empty: '○',
  arrow: '›',
  bullet: '•',
  border: 'round',
  spark: ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'],
  brand: ['›', 'b', '_'],
  divider: '─',
}

const ASCII: Glyphs = {
  filled: '[*]',
  check: '[x]',
  empty: '[ ]',
  arrow: '>',
  bullet: '-',
  border: 'classic',
  spark: ['.', ':', '-', '=', '+', '*', '#'],
  brand: ['>', 'b', '_'],
  divider: '-',
}

export function glyphs(ascii: boolean): Glyphs {
  return ascii ? ASCII : UNICODE
}

// Tone palette. Under plainColor we return undefined for accents so Ink uses the terminal
// default — keeps NO_COLOR honest while letting structure (borders, layout) carry the design.
export interface Tone {
  accent: string | undefined
  ok: string | undefined
  warn: string | undefined
  bad: string | undefined
  muted: string | undefined
  brandMid: string | undefined
}

export function tones(plainColor: boolean): Tone {
  if (plainColor) {
    return { accent: undefined, ok: undefined, warn: undefined, bad: undefined, muted: 'gray', brandMid: undefined }
  }
  return { accent: 'cyan', ok: 'green', warn: 'yellow', bad: 'red', muted: 'gray', brandMid: hex(0.5) }
}
