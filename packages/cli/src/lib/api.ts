import { ByteError, exitForStatus } from './errors'

interface RequestOptions {
  body?: unknown
  auth?: string
}

export class ByteApi {
  private readonly baseUrl: string
  private readonly token?: string

  constructor(baseUrl: string, token?: string) {
    this.baseUrl = baseUrl.replace(/\/+$/, '')
    this.token = token
  }

  async request<T = any>(method: string, path: string, opts: RequestOptions = {}): Promise<T> {
    const headers: Record<string, string> = { Accept: 'application/json' }
    const auth = opts.auth ?? this.token
    if (auth) headers.Authorization = `Bearer ${auth}`
    if (opts.body !== undefined) headers['Content-Type'] = 'application/json'

    let res: Response
    try {
      res = await fetch(`${this.baseUrl}${path}`, {
        method,
        headers,
        body: opts.body === undefined ? undefined : JSON.stringify(opts.body),
      })
    } catch (err) {
      const message = err instanceof Error ? err.message : 'network error'
      throw new ByteError(`Cannot reach ${this.baseUrl} (${message})`, 'BYTE_API_OFFLINE', 5, 0)
    }

    const text = await res.text()
    let data: any
    if (text) {
      try {
        data = JSON.parse(text)
      } catch {
        data = text
      }
    }

    if (!res.ok) {
      const detail = (data && typeof data === 'object' && (data.detail ?? data.error)) || res.statusText
      const code = typeof detail === 'string' ? detail : 'BYTE_HTTP_ERROR'
      const message = typeof detail === 'string' ? detail : JSON.stringify(detail)
      throw new ByteError(message, code, exitForStatus(res.status), res.status)
    }
    return data as T
  }

  // --- device auth ---
  deviceStart(clientName: string) {
    return this.request('POST', '/api/v1/auth/device/start', { body: { client_name: clientName } })
  }

  deviceToken(deviceCode: string) {
    return this.request('POST', '/api/v1/auth/device/token', { body: { device_code: deviceCode } })
  }

  me() {
    return this.request('GET', '/api/v1/auth/me')
  }

  cliLogout() {
    return this.request('POST', '/api/v1/auth/cli/logout', { body: {} })
  }

  sessions() {
    return this.request('GET', '/api/v1/cli/sessions')
  }

  revokeSession(id: string) {
    return this.request('DELETE', `/api/v1/cli/sessions/${encodeURIComponent(id)}`)
  }

  createCiToken(name: string) {
    return this.request('POST', '/api/v1/cli/tokens', { body: { name, scope: 'ci' } })
  }

  // --- Byte keys ---
  keysList() {
    return this.request('GET', '/api/v1/keys')
  }

  keysCreate(body: Record<string, unknown>) {
    return this.request('POST', '/api/v1/keys', { body })
  }

  keysRevoke(id: number) {
    return this.request('DELETE', `/api/v1/keys/${id}`)
  }

  keysRotate(id: number) {
    return this.request('POST', `/api/v1/keys/${id}/rotate`, { body: {} })
  }

  // --- providers (BYOK) ---
  providersList() {
    return this.request('GET', '/api/v1/model-connections')
  }

  providersAdd(body: Record<string, unknown>) {
    return this.request('POST', '/api/v1/model-connections', { body })
  }

  providersRotate(id: number, apiKey: string) {
    return this.request('PATCH', `/api/v1/model-connections/${id}`, { body: { api_key: apiKey } })
  }

  providersTest(id: number) {
    return this.request('POST', `/api/v1/model-connections/${id}/fetch-models`, { body: {} })
  }

  // --- optimizations ---
  optShow() {
    return this.request('GET', '/api/v1/optimizations')
  }

  optPatch(body: Record<string, unknown>) {
    return this.request('PATCH', '/api/v1/optimizations', { body })
  }

  // --- observability ---
  usage(granularity: string) {
    return this.request('GET', `/api/v1/usage/timeseries?granularity=${encodeURIComponent(granularity)}`)
  }

  dashboard() {
    return this.request('GET', '/api/v1/dashboard/summary')
  }

  cacheStats() {
    return this.request('GET', '/api/v1/cache/stats')
  }

  costs() {
    return this.request('GET', '/api/v1/costs/breakdown')
  }

  health() {
    return this.request('GET', '/api/v1/health')
  }

  // --- batch jobs ---
  batchList() {
    return this.request('GET', '/api/v1/batch/jobs')
  }

  batchSubmit(body: Record<string, unknown>) {
    return this.request('POST', '/api/v1/batch/jobs', { body })
  }

  batchGet(id: string) {
    return this.request('GET', `/api/v1/batch/jobs/${encodeURIComponent(id)}`)
  }

  batchRun(id: string) {
    return this.request('POST', `/api/v1/batch/jobs/${encodeURIComponent(id)}/run`, { body: {} })
  }

  // --- gateway (authenticated with a byte_sk_live_ key, not the control token) ---
  chat(byteKey: string, body: Record<string, unknown>) {
    return this.request('POST', '/v1/chat/completions', { body, auth: byteKey })
  }

  models(byteKey: string) {
    return this.request('GET', '/v1/models', { auth: byteKey })
  }

  probeMessages(byteKey: string) {
    return this.request('POST', '/v1/messages', {
      auth: byteKey,
      body: { model: 'byte-default', max_tokens: 1, messages: [{ role: 'user', content: 'ping' }] },
    })
  }
}
