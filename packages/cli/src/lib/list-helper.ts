import { ByteApi } from './api'
import { renderTable } from './output'

// Shared scaffold for the `*/list` (and `sessions`) commands. They all repeat the same
// shape: require a token, call one API method, unwrap an array out of the envelope, and
// then either return it raw (--json) or render a table — with a friendly one-liner when
// the list is empty. Each command supplies only its per-resource differences (which API
// call, how the array is keyed, the empty message, the table headers, and the row mapper);
// the control flow and the exact return value (always the unwrapped array) live here.
//
// The host is the minimal slice of the command this helper needs. Commands pass an adapter
// built from `this` (their requireToken/api/jsonEnabled/log are protected, so they wrap them
// in closures), which keeps this helper out of the BaseCommand class while preserving the
// identical token-check → fetch → unwrap → render sequence.
export interface ListHost {
  requireToken(): void
  api(): ByteApi
  json(): boolean
  log(message: string): void
}

export interface ListSpec<T = any> {
  // Performs the actual API call. Receives the resolved client so the spec stays declarative.
  fetch(api: ByteApi): Promise<any>
  // Property the array lives under in the response envelope (e.g. 'connections', 'jobs',
  // 'servers'). Omit when the response IS the array (keys/sessions return a bare array).
  key?: string
  // When a keyed array is nullish, fall back to treating the whole response as the array
  // (matches `res.<key> ?? res ?? []`). Set false to stop at the key (matches `res.<key> ?? []`).
  rootFallback?: boolean
  // Message shown (and returned-through) when there are no rows.
  empty: string
  headers: string[]
  row(item: T): Array<string | number | null | undefined>
}

// Reproduce each command's original unwrap exactly:
//   keyed + rootFallback  -> res?.[key] ?? res ?? []      (providers, batch)
//   keyed, no rootFallback -> res?.[key] ?? []            (mcp)
//   no key                 -> res ?? []                   (keys, sessions: bare array)
function unwrap(res: any, key?: string, rootFallback = true): any[] {
  if (key) {
    const keyed = res?.[key]
    if (keyed !== null && keyed !== undefined) return keyed
    return rootFallback ? (res ?? []) : []
  }
  return res ?? []
}

export async function renderList<T = any>(host: ListHost, spec: ListSpec<T>): Promise<any[]> {
  host.requireToken()
  const res: any = await spec.fetch(host.api())
  const rows: any[] = unwrap(res, spec.key, spec.rootFallback)
  if (host.json()) return rows
  if (!rows.length) {
    host.log(spec.empty)
    return rows
  }
  host.log(renderTable(spec.headers, rows.map((item) => spec.row(item as T))))
  return rows
}
