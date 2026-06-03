import { ByteApi } from './api'

// Shared core for "connect an upstream provider, import its models, enable one so the
// gateway can route immediately". The setup wizard (Ink island + clack + headless paths)
// and `providers add` all repeat this providersAdd → read models → modelEnable sequence;
// only their prompting/UX differs. Each caller builds the request body and decides which
// model to enable and how to treat an enable failure; this module owns the API calls and
// the response-shape normalization so those stay identical everywhere.

// How to read the imported model list out of the providersAdd response. Different call
// sites historically preferred different envelopes; each value reproduces one exactly:
//   'res-first'   res.models ?? fetch_result.models ?? []   (clack setup, Ink port)
//   'res-only'    res.models ?? []                          (headless setup)
//   'fetch-first' fetch_result.models ?? res.models ?? []   (providers add)
export type ModelOrder = 'res-first' | 'res-only' | 'fetch-first'

export interface ProviderModel {
  id?: number
  byte_alias?: string
  model_id?: string
  [k: string]: unknown
}

export interface AddProviderResult {
  res: any
  models: ProviderModel[]
  connId?: number
  imported: number
}

function modelsFrom(res: any, order: ModelOrder): ProviderModel[] {
  const fromRes: ProviderModel[] | undefined = res?.models
  const fromFetch: ProviderModel[] | undefined = res?.fetch_result?.models
  switch (order) {
    case 'res-only':
      return fromRes ?? []
    case 'fetch-first':
      return fromFetch ?? fromRes ?? []
    case 'res-first':
    default:
      return fromRes ?? fromFetch ?? []
  }
}

// POST the connection, then normalize the bits every caller needs: the imported model list
// (in the caller's preferred envelope order), the connection id, and the imported count.
// The raw response is returned too so callers can read path-specific fields (fetch_result
// status/last_error, fetch_error) for their own success/failure messaging.
export async function addProvider(
  api: ByteApi,
  opts: { body: Record<string, unknown>; idempotencyKey?: string; modelOrder: ModelOrder },
): Promise<AddProviderResult> {
  const res: any = await api.providersAdd(opts.body, opts.idempotencyKey)
  return {
    res,
    models: modelsFrom(res, opts.modelOrder),
    connId: res.id ?? res.connection?.id,
    imported: res.fetch_result?.imported ?? res.imported ?? 0,
  }
}

// The A/B "did the model import fail" predicate, shared verbatim by the Ink port and the
// clack retry loop. Takes the three signals explicitly because the clack loop tracks a
// local fetch_result that diverges from res.fetch_result after a retry.
export function importFailed(signals: { fetchStatus?: unknown; fetchError?: unknown; lastError?: unknown }): boolean {
  return signals.fetchStatus === 'error' || Boolean(signals.fetchError) || Boolean(signals.lastError)
}

// Enable a specific imported model (by byte_alias) so the gateway can route to it right
// away — imported models arrive disabled. No-ops when the alias is unknown or the model
// carries no id (truthy guard, matching the original call sites). Returns the matched model
// so callers can keep using it. Any modelEnable failure propagates: each caller wraps this
// in its own policy (setup's warnStep, providers-add's silent .catch).
export async function enableModelByAlias(api: ByteApi, models: ProviderModel[], alias: string): Promise<ProviderModel | undefined> {
  const picked = models.find((m) => m.byte_alias === alias)
  if (picked?.id) await api.modelEnable(picked.id)
  return picked
}

// Enable the first imported model (headless paths pick model[0]). Same guard/propagation.
export async function enableFirstModel(api: ByteApi, models: ProviderModel[]): Promise<ProviderModel | undefined> {
  const first = models[0]
  if (first?.id) await api.modelEnable(first.id)
  return first
}
