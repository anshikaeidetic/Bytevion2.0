import { chmodSync, existsSync, mkdirSync, statSync } from 'node:fs'
import { homedir } from 'node:os'
import { join } from 'node:path'

import { ByteError } from './errors'

// Resolve and prepare the per-user Byte home (~/.byte, or $BYTE_HOME). Every IO command
// funnels through here on its first path lookup, so this is the one place that must turn a
// hostile BYTE_HOME (a regular file, a symlink to one, a read-only mount) into a clean
// BYTE_* error instead of letting a raw Node fs error (EEXIST/EACCES) escape to the user
// and the --json envelope.
//
// BV-050: when BYTE_HOME points at an EXISTING non-directory, mkdirSync would throw a raw
//   EEXIST. We detect that first and raise ByteError('…','BYTE_HOME_INVALID',4) so the
//   failure is a typed not-configured error, never a raw errno.
// BV-028: the 0700 mode is applied UNCONDITIONALLY (not only when we create the dir), so a
//   pre-existing, loosely-permissioned ~/.byte is re-tightened on every run and a stored
//   token cannot sit world-readable. chmod is best-effort on platforms that ignore POSIX
//   modes (Windows), where it is a harmless no-op.
export function byteDir(): string {
  const dir = process.env.BYTE_HOME || join(homedir(), '.byte')

  // If something already exists at the path, it MUST be a directory. A file (or a symlink to
  // a file) there means mkdirSync would throw EEXIST; surface a typed error instead.
  if (existsSync(dir)) {
    let isDir: boolean
    try {
      isDir = statSync(dir).isDirectory()
    } catch (err: any) {
      throw new ByteError(
        `BYTE_HOME at ${dir} could not be read (${err?.code ?? err?.message ?? 'unknown error'}).`,
        'BYTE_HOME_INVALID',
        4,
      )
    }
    if (!isDir) {
      throw new ByteError(
        `BYTE_HOME at ${dir} is not a directory. Point BYTE_HOME at a writable directory (or unset it to use ~/.byte).`,
        'BYTE_HOME_INVALID',
        4,
      )
    }
  } else {
    // Create it (and any parents). A failure here (read-only parent, permission denied) is
    // turned into the same typed error rather than a raw fs Error reaching the user.
    try {
      mkdirSync(dir, { recursive: true, mode: 0o700 })
    } catch (err: any) {
      throw new ByteError(
        `BYTE_HOME at ${dir} could not be created (${err?.code ?? err?.message ?? 'unknown error'}). Point BYTE_HOME at a writable directory.`,
        'BYTE_HOME_INVALID',
        4,
      )
    }
  }

  // Re-tighten the permissions every run (BV-028): a pre-existing dir created by an older
  // build, or one with a loose umask, is brought back to owner-only. Best-effort: on a
  // filesystem/OS that does not honor POSIX modes this throws and we ignore it (the dir is
  // still usable; the mode just was not enforceable there).
  try {
    chmodSync(dir, 0o700)
  } catch {
    // Windows / non-POSIX volumes ignore chmod; not a failure.
  }

  return dir
}

export function configPath(): string {
  return join(byteDir(), 'config.json')
}

export function credentialsPath(): string {
  return join(byteDir(), 'credentials.json')
}

function xdgConfigHome(): string {
  return process.env.XDG_CONFIG_HOME || join(homedir(), '.config')
}

// Canonical config locations for the coding agents Byte auto-wires. Centralised here so
// detection (detect.ts) and the writers (integrations.ts) never disagree on a path.
export function codexConfigPath(): string {
  return join(process.env.CODEX_HOME || join(homedir(), '.codex'), 'config.toml')
}

export function zedSettingsPath(): string {
  return join(xdgConfigHome(), 'zed', 'settings.json')
}
