import pc from 'picocolors'

// @clack/prompts is ESM-only; this package is CommonJS. A plain `import()` would be
// down-leveled by TS to require() and break with ERR_REQUIRE_ESM, so hide it behind
// `new Function` — Node then runs a real dynamic import (same trick bin/run.js uses).
// This module is the ONLY place that touches clack; swapping libraries means editing
// only this file.
type Clack = any
let _clack: Promise<Clack> | undefined
const importESM = new Function('s', 'return import(s)') as (s: string) => Promise<any>
function clack(): Promise<Clack> {
  if (!_clack) _clack = importESM('@clack/prompts')
  return _clack
}

export const theme = {
  accent: (s: string) => pc.cyan(s),
  ok: (s: string) => pc.green(s),
  warn: (s: string) => pc.yellow(s),
  bad: (s: string) => pc.red(s),
  muted: (s: string) => pc.dim(s),
  bold: (s: string) => pc.bold(s),
}

// The Byte signature: a `›b_` prompt glyph and a cyan→blue gradient wordmark. picocolors
// has no true gradient, so the letters step across a cyan→blue ramp; degrades to plain
// text under NO_COLOR/BYTE_PLAIN. The ONE CJS copy: the home dashboard renders this banner
// too (the Ink island's Brand.tsx is the separate ESM side of the build boundary).
export function banner(): string {
  const plain = Boolean(process.env.NO_COLOR) || process.env.BYTE_PLAIN === '1'
  const mark = `${pc.dim('›')}${pc.bold(pc.cyanBright('b'))}${pc.dim('_')}`
  if (plain) return `${mark} BYTE`
  const ramp = [pc.cyanBright, pc.cyan, pc.blue, pc.blueBright]
  const name = 'BYTE'
    .split('')
    .map((ch, i) => pc.bold(ramp[i % ramp.length](ch)))
    .join('')
  return `${mark}  ${name}`
}

function guard<T>(value: T | symbol, c: Clack): T {
  if (c.isCancel(value)) {
    c.cancel('Cancelled — no changes made.')
    process.exit(130)
  }
  return value as T
}

export async function intro(message: string): Promise<void> {
  ;(await clack()).intro(message)
}

export async function outro(message: string): Promise<void> {
  ;(await clack()).outro(message)
}

export async function note(message: string, title?: string): Promise<void> {
  ;(await clack()).note(message, title)
}

export const log = {
  async info(message: string): Promise<void> {
    ;(await clack()).log.info(message)
  },
  async success(message: string): Promise<void> {
    ;(await clack()).log.success(message)
  },
  async warn(message: string): Promise<void> {
    ;(await clack()).log.warn(message)
  },
  async error(message: string): Promise<void> {
    ;(await clack()).log.error(message)
  },
  async step(message: string): Promise<void> {
    ;(await clack()).log.step(message)
  },
}

export async function text(opts: {
  message: string
  placeholder?: string
  defaultValue?: string
  initialValue?: string
  validate?: (value: string) => string | undefined
}): Promise<string> {
  const c = await clack()
  return guard<string>(await c.text(opts), c)
}

export async function password(opts: {
  message: string
  mask?: string
  validate?: (value: string) => string | undefined
}): Promise<string> {
  const c = await clack()
  return guard<string>(await c.password(opts), c)
}

export interface SelectOption<T extends string> {
  value: T
  label: string
  hint?: string
}

export async function select<T extends string>(opts: {
  message: string
  options: Array<SelectOption<T>>
  initialValue?: T
  maxItems?: number
}): Promise<T> {
  const c = await clack()
  return guard<T>(await c.select(opts), c)
}

// Type-ahead picker for long option lists (the 50-tool registry): type to filter,
// arrows to move. Falls back to the plain select when autocomplete is unavailable.
export async function searchSelect<T extends string>(opts: {
  message: string
  options: Array<SelectOption<T>>
  initialValue?: T
  maxItems?: number
}): Promise<T> {
  const c = await clack()
  const picker = (c as Record<string, any>).autocomplete
  if (typeof picker !== 'function') return select(opts)
  return guard<T>(
    await picker({
      message: opts.message,
      options: opts.options,
      initialValue: opts.initialValue,
      maxItems: opts.maxItems ?? 12,
      placeholder: 'Type to filter…',
    }),
    c,
  )
}

export async function multiselect<T extends string>(opts: {
  message: string
  options: Array<SelectOption<T>>
  initialValues?: T[]
  required?: boolean
}): Promise<T[]> {
  const c = await clack()
  return guard<T[]>(await c.multiselect(opts), c)
}

export async function confirm(opts: { message: string; initialValue?: boolean }): Promise<boolean> {
  const c = await clack()
  return guard<boolean>(await c.confirm(opts), c)
}

export interface Spinner {
  start(message?: string): void
  stop(message?: string, code?: number): void
  message(message?: string): void
}

export async function spinner(): Promise<Spinner> {
  return (await clack()).spinner()
}

export async function revealSecret(label: string, value: string): Promise<void> {
  const c = await clack()
  c.note(`${pc.cyan(value)}\n\n${pc.dim('Copy it now — this is shown only once.')}`, label)
}

export async function cancelAndExit(message = 'Cancelled — no changes made.'): Promise<never> {
  const c = await clack()
  c.cancel(message)
  process.exit(130)
}
