import { Flags } from '@oclif/core'

import { BaseCommand } from '../base'
import { setByteKey } from '../lib/credentials'
import { promptHidden } from '../lib/util'

export default class Init extends BaseCommand {
  static description = 'Guided setup: add a provider key, choose a preset, and create your Byte API key.'

  static aliases = ['onboard']

  static flags = {
    'provider-key': Flags.string({ description: 'Upstream provider API key (BYOK)', env: 'BYTE_PROVIDER_KEY' }),
    preset: Flags.string({
      description: 'Optimization preset',
      options: ['balanced', 'max_savings', 'lowest_latency', 'reliability_first'],
      default: 'balanced',
    }),
    'key-name': Flags.string({ description: 'Name for the Byte API key', default: 'cli' }),
    'skip-provider': Flags.boolean({ description: 'Skip adding a provider key' }),
  }

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Init)
    this.requireToken(flags)
    const profile = this.profileFrom(flags)
    const api = this.api(flags)
    const json = this.jsonEnabled()

    let providerKey = flags['provider-key']
    if (!providerKey && !flags['skip-provider'] && !json && process.stdin.isTTY) {
      providerKey = await promptHidden('Upstream provider API key (leave blank to skip): ')
    }

    let imported = 0
    if (providerKey) {
      const conn: any = await api.providersAdd({ api_key: providerKey, gateway_mode: 'byte_auto', auto_fetch: true })
      imported = conn.fetch_result?.imported ?? conn.imported ?? 0
      if (!json) this.log(`Provider connected — ${imported} model(s) imported.`)
    } else if (!json) {
      this.log('No provider key added (add one later with `byte providers add`).')
    }

    await api.optPatch({ default_mode: flags.preset })
    if (!json) this.log(`Optimization preset set to "${flags.preset}".`)

    const keyRes: any = await api.keysCreate({ name: flags['key-name'], preset: flags.preset })
    setByteKey(profile, keyRes.key)
    if (!json) {
      this.log('')
      this.log('Byte API key created and saved to this profile:')
      this.log(`  ${keyRes.key}`)
      this.log('')
      this.log('Next:')
      this.log('  byte integrate codex          # or claude-code, cursor, cline, aider, openai, anthropic')
      this.log('  byte run "hello from byte"')
      this.log('  byte usage')
    }
    return { provider_models_imported: imported, preset: flags.preset, byte_key: keyRes.key }
  }
}
