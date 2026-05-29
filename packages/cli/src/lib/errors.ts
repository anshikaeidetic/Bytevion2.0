// Exit codes (mirrors the dashboard error vocabulary):
//   0 ok, 2 usage (oclif default), 3 auth, 4 not-configured, 5 offline, 6 upstream
export class ByteError extends Error {
  readonly code: string
  readonly exit: number
  readonly status?: number

  constructor(message: string, code = 'BYTE_ERROR', exit = 1, status?: number) {
    super(message)
    this.name = 'ByteError'
    this.code = code
    this.exit = exit
    this.status = status
  }
}

export function exitForStatus(status: number): number {
  if (status === 0) return 5
  if (status === 401 || status === 403) return 3
  if (status === 404 || status === 503) return 4
  if (status >= 500) return 6
  return 1
}
