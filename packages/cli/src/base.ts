import { Command, Flags } from '@oclif/core'

import { ByteApi } from './lib/api'
import { DEFAULT_BASE_URL, getProfile, profileName } from './lib/config'
import { getByteKey, getToken } from './lib/credentials'
import { ByteError } from './lib/errors'
import { friendlyError, renderErrorPanel } from './lib/friendly'

export abstract class BaseCommand extends Command {
  static enableJsonFlag = true

  static baseFlags = {
    profile: Flags.string({ description: 'Configuration profile to use', env: 'BYTE_PROFILE' }),
    'base-url': Flags.string({ description: 'Override the API base URL', env: 'BYTE_BASE_URL' }),
  }

  protected profileFrom(flags: Record<string, any>): string {
    return profileName(flags.profile)
  }

  protected baseUrlFrom(flags: Record<string, any>): string {
    return flags['base-url'] || getProfile(this.profileFrom(flags)).base_url || DEFAULT_BASE_URL
  }

  protected api(flags: Record<string, any>, opts: { auth?: boolean } = {}): ByteApi {
    const token = opts.auth === false ? undefined : getToken(this.profileFrom(flags))
    return new ByteApi(this.baseUrlFrom(flags), token)
  }

  protected requireToken(flags: Record<string, any>): string {
    const stored = getToken(this.profileFrom(flags))
    if (!stored) {
      throw new ByteError('Not signed in. Run `byte login` first.', 'BYTE_AUTH_REQUIRED', 3)
    }
    return stored
  }

  protected requireByteKey(flags: Record<string, any>): string {
    const key = getByteKey(this.profileFrom(flags))
    if (!key) {
      throw new ByteError('No Byte API key for this profile. Run `byte init` or `byte keys create`.', 'BYTE_KEY_REQUIRED', 4)
    }
    return key
  }

  protected optionalByteKey(flags: Record<string, any>): string | undefined {
    return getByteKey(this.profileFrom(flags))
  }

  protected async catch(err: Error & { exitCode?: number }): Promise<unknown> {
    if (err instanceof ByteError) {
      // --json callers want the machine-readable oclif error; humans get a panel that
      // says what broke, why, and the exact next command — then we exit with the code.
      if (this.jsonEnabled()) {
        return this.error(err.message, { code: err.code, exit: err.exit })
      }
      this.logToStderr(renderErrorPanel(friendlyError(err), err.code))
      return this.exit(err.exit)
    }
    return super.catch(err)
  }
}
