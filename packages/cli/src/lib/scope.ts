import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'

// Scope identity for the K2 scope-identity enabler. A wired tool gets a per-(tool,
// workspace) Byte key so the gateway can attribute memory / receipts / routing to the
// exact integration that produced a request, not the org as a whole. The workspace is
// hashed (never the raw remote URL or path) so it is a stable, opaque identifier that
// does not leak a private repo URL or a local filesystem layout into the key's profile.

export interface ScopeIdentity {
  // The harness/integration id being wired (e.g. "claude-code", "codex", "cursor").
  tool: string
  // First 16 hex chars of sha256 over the git remote URL when in a repo, else the cwd.
  // 16 hex chars (64 bits) is ample to distinguish a developer's repos without bloating
  // the stored profile, and matches the 16-char convention used for key fingerprints.
  workspace: string
}

// Resolve the current workspace's origin remote URL, or '' when not in a git repo (or
// git is unavailable). execFileSync (not execSync) avoids any shell so a hostile path
// cannot inject; failures are swallowed because "no remote" is a normal, expected case
// (a fresh repo, a tarball checkout, a non-git directory) and must never break wiring.
export function gitRemoteUrl(cwd: string = process.cwd()): string {
  try {
    const out = execFileSync('git', ['config', '--get', 'remote.origin.url'], {
      cwd,
      stdio: ['ignore', 'pipe', 'ignore'],
      encoding: 'utf8',
      timeout: 2000,
      windowsHide: true,
    })
    return out.trim()
  } catch {
    return ''
  }
}

// The stable workspace key: sha256(gitRemoteUrl || cwd), first 16 hex chars. Preferring
// the remote URL means the SAME repo cloned to two paths shares one workspace identity;
// falling back to the absolute cwd keeps non-git directories distinct from one another.
export function workspaceId(cwd: string = process.cwd(), remote?: string): string {
  const basis = (remote ?? gitRemoteUrl(cwd)) || cwd
  return createHash('sha256').update(basis, 'utf8').digest('hex').slice(0, 16)
}

// Build the {tool, workspace} scope stamped into a freshly minted Byte key. Pure given an
// explicit cwd/remote, so it is unit-testable without touching a real git repo.
export function deriveScope(tool: string, cwd: string = process.cwd(), remote?: string): ScopeIdentity {
  return { tool, workspace: workspaceId(cwd, remote) }
}
