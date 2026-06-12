// Exit codes (mirrors the dashboard error vocabulary):
//   0 ok, 2 usage (oclif default), 3 auth, 4 not-configured, 5 offline, 6 upstream
//   BYTE_API_TIMEOUT also exits 5: the request never reached a server answer, so it
//   sits alongside offline as a "could not complete the round-trip" failure.
export class ByteError extends Error {
  readonly code: string
  readonly exit: number
  readonly status?: number
  // Server-issued correlation id (X-Request-ID echoed back), when the failure carried a
  // response. Surfaced in the error panel so a user can quote it in a bug report.
  requestId?: string

  constructor(message: string, code = 'BYTE_ERROR', exit = 1, status?: number, requestId?: string) {
    super(message)
    this.name = 'ByteError'
    this.code = code
    this.exit = exit
    this.status = status
    this.requestId = requestId
  }
}

export function exitForStatus(status: number): number {
  if (status === 0) return 5
  if (status === 401 || status === 403) return 3
  // 404 is the only "not-configured" (route/model missing) status. 503 is a transient
  // server-side failure and belongs with the rest of the 5xx family (exit 6), not 4:
  // otherwise a momentary outage looks identical to "you have not set this up" and a CI
  // script cannot branch transient-vs-misconfigured on the exit code.
  if (status === 404) return 4
  if (status === 429) return 6
  if (status >= 500) return 6
  return 1
}

// Build a ByteError from a parsed gateway error body. The gateway emits an
// OpenAI/Anthropic-compatible envelope `{error:{message,type,code}, detail}`: prefer the
// machine-readable `code` (a BYTE_* code) so remediation maps correctly, and the rich
// `message` (which carries the real upstream reason) for display. Falls back to the legacy
// top-level `detail` string and finally the HTTP status text so nothing is ever lost.
export function byteErrorFromResponse(data: unknown, status: number, statusText: string): ByteError {
  let code = 'BYTE_HTTP_ERROR'
  let message = statusText || 'request failed'
  if (data && typeof data === 'object') {
    const body = data as Record<string, any>
    const err = body.error
    if (err && typeof err === 'object') {
      if (typeof err.code === 'string' && err.code) code = err.code
      else if (typeof body.detail === 'string' && body.detail) code = body.detail
      if (typeof err.message === 'string' && err.message) message = err.message
    } else if (typeof err === 'string' && err) {
      code = err
      message = err
    } else if (typeof body.detail === 'string' && body.detail) {
      code = body.detail
      message = body.detail
    } else if (body.detail && typeof body.detail === 'object' && !Array.isArray(body.detail)) {
      // Structured detail {code, detail} (e.g. the MCP test endpoint): lift the machine
      // code for remediation and keep the server's reason as the display message. An
      // array detail (FastAPI validation errors) stays on the statusText fallback.
      const structured = body.detail as Record<string, any>
      if (typeof structured.code === 'string' && structured.code) {
        code = structured.code
        message = typeof structured.detail === 'string' && structured.detail ? structured.detail : structured.code
      }
    }
  } else if (typeof data === 'string' && data) {
    message = data
  }
  return new ByteError(message, code, exitForStatus(status), status)
}
