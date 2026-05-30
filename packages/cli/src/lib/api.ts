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

  // Enable an imported provider model so the gateway can route to it. Imported models
  // arrive disabled; without enabling at least one, the gateway returns
  // BYTE_ALIAS_NOT_CONFIGURED. Setup/providers-add call this on the model the user picks.
  modelEnable(id: number) {
    return this.request('PATCH', `/api/v1/models/${id}`, { body: { enabled: true } })
  }

  modelsList() {
    return this.request('GET', '/api/v1/models')
  }

  // Toggle direct-vs-Byte comparison eligibility. Two priced models with compare on
  // form the auto-pair `byte compare` needs; one is enough for `byte compare --model <alias>`.
  modelCompare(id: number, on: boolean) {
    return this.request('PATCH', `/api/v1/models/${id}`, { body: { compare_enabled: on } })
  }

  // --- MCP servers (Byte-hosted) ---
  mcpServers() {
    return this.request('GET', '/api/v1/mcp/servers')
  }

  mcpAdd(body: Record<string, unknown>) {
    return this.request('POST', '/api/v1/mcp/servers', { body })
  }

  mcpRemove(id: number) {
    return this.request('DELETE', `/api/v1/mcp/servers/${id}`)
  }

  mcpTest(id: number) {
    return this.request('POST', `/api/v1/mcp/servers/${id}/test`, { body: {} })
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

  requests() {
    return this.request('GET', '/api/v1/requests')
  }

  requestDetail(id: string | number) {
    return this.request('GET', `/api/v1/requests/${encodeURIComponent(String(id))}`)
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

  // --- compare (direct vs Byte) — Server-Sent Events ---
  async *compareStream(body: Record<string, unknown>): AsyncGenerator<any> {
    let res: Response
    try {
      res = await fetch(`${this.baseUrl}/api/v1/compare/chat`, {
        method: 'POST',
        headers: {
          ...(this.token ? { Authorization: `Bearer ${this.token}` } : {}),
          'Content-Type': 'application/json',
          Accept: 'text/event-stream',
        },
        body: JSON.stringify(body),
      })
    } catch (err) {
      const message = err instanceof Error ? err.message : 'network error'
      throw new ByteError(`Cannot reach ${this.baseUrl} (${message})`, 'BYTE_API_OFFLINE', 5, 0)
    }
    if (!res.ok) {
      const text = await res.text().catch(() => '')
      let detail: any = res.statusText
      try {
        detail = JSON.parse(text).detail ?? detail
      } catch {
        /* keep statusText */
      }
      const code = typeof detail === 'string' ? detail : 'BYTE_HTTP_ERROR'
      throw new ByteError(typeof detail === 'string' ? detail : JSON.stringify(detail), code, exitForStatus(res.status), res.status)
    }
    const reader = res.body?.getReader()
    if (!reader) return
    const decoder = new TextDecoder()
    let buffer = ''
    for (;;) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      const parts = buffer.split('\n\n')
      buffer = parts.pop() ?? ''
      for (const part of parts) {
        for (const line of part.split('\n')) {
          const trimmed = line.trim()
          if (!trimmed.startsWith('data:')) continue
          const raw = trimmed.slice(5).trim()
          if (!raw || raw === '[DONE]') continue
          try {
            yield JSON.parse(raw)
          } catch {
            /* ignore non-JSON keepalives */
          }
        }
      }
    }
  }
}
