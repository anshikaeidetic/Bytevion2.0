import { spawn } from 'node:child_process'

export function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

// Spawn a detached opener and resolve true once it launches without an immediate spawn
// error. A spawn failure (ENOENT, blocked) fires the child's `error` event, which rejects;
// when nothing errors within a short grace window we assume the launch took (the browser
// opens asynchronously). The child is detached + unref'd so it never holds the CLI open.
export function spawnDetached(command: string, args: string[]): Promise<boolean> {
  return new Promise<boolean>((resolve, reject) => {
    let settled = false
    const finish = (fn: () => void): void => {
      if (settled) return
      settled = true
      fn()
    }
    try {
      const child = spawn(command, args, { stdio: 'ignore', detached: true, windowsHide: true })
      child.once('error', (err) => finish(() => reject(err)))
      child.unref()
      // No error in the grace window => treat as launched. 400ms is long enough to catch a
      // synchronous ENOENT/EPERM but short enough not to delay the login prompt noticeably.
      setTimeout(() => finish(() => resolve(true)), 400)
    } catch (err) {
      finish(() => reject(err))
    }
  })
}

// Open a URL in the user's default browser. Returns true on a successful launch and false
// when no opener works (e.g. a locked-down or headless shell), so the caller can print the
// URL for the user to open manually instead of silently appearing to hang.
//
// On Windows the legacy `cmd /c start "" url` is unreliable in a non-admin shell, so we try
// PowerShell's `Start-Process` first (which honors the default browser) and fall back to the
// shell `start` builtin. macOS uses `open`; everything else uses `xdg-open`.
export async function openBrowser(url: string): Promise<boolean> {
  const platform = process.platform
  const attempts: Array<[string, string[]]> =
    platform === 'win32'
      ? [
          ['powershell', ['-NoProfile', '-NonInteractive', '-Command', 'Start-Process', url]],
          // The empty "" is start's window-title argument; without it a quoted URL is
          // mistaken for the title and nothing opens.
          ['cmd', ['/c', 'start', '""', url]],
        ]
      : platform === 'darwin'
        ? [['open', [url]]]
        : [['xdg-open', [url]]]

  for (const [command, args] of attempts) {
    try {
      if (await spawnDetached(command, args)) return true
    } catch {
      // try the next opener
    }
  }
  return false
}

// Resolve to `fallback` if the promise does not settle within `ms`, used so network
// probes (e.g. integrate --list) never hang the UI.
export async function withTimeout<T>(promise: Promise<T>, ms: number, fallback: T): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined
  const timeout = new Promise<T>((resolve) => {
    timer = setTimeout(() => resolve(fallback), ms)
  })
  try {
    return await Promise.race([promise, timeout])
  } finally {
    if (timer) clearTimeout(timer)
  }
}
