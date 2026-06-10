import { Hook } from '@oclif/core'

import { ByteApi } from '../../lib/api'
import { DEFAULT_BASE_URL, getProfile, profileName } from '../../lib/config'
import { getByteKey, getToken } from '../../lib/credentials'
import { HomeData, loadHomeData, renderHome } from '../../lib/home'
import { maskKey } from '../../lib/output'
import { interactive } from '../../lib/tty'
import * as ui from '../../lib/ui'

// oclif runs init hooks before it would print help. Bare `byte` (no command) in a real
// terminal opens the live home dashboard + an interactive menu; anything else (a command,
// a pipe, CI, --help) returns and lets oclif behave normally.
const hook: Hook<'init'> = async function (opts) {
  if (opts.id !== undefined) return
  const argv = opts.argv ?? []
  if (argv.length > 0) return
  if (!interactive()) return

  const profile = profileName()
  const prof = getProfile(profile)
  const token = getToken(profile)
  const signedIn = Boolean(token)
  const byteKey = getByteKey(profile)

  // Live, branded home dashboard. Every cell is best-effort: an unreachable service or a
  // signed-out profile degrades to a dim placeholder rather than blocking the screen.
  let data: HomeData = { savingsSeries: [], savedTotal: 0, tokensTotal: 0, byteKeyMasked: maskKey(byteKey), gateway: 'unknown' }
  if (signedIn) {
    const api = new ByteApi(prof.base_url || DEFAULT_BASE_URL, token)
    const loaded = await loadHomeData(api, byteKey, profile).catch(() => undefined)
    if (loaded) data = { ...data, ...loaded }
  }

  // Full-screen Ink home dashboard + quick-actions menu, when the terminal supports it. Any
  // failure inside the island returns {status:'fallback'} and we drop straight through to the
  // existing clack dashboard below — nothing regresses. The producer already emits the island's
  // contract shape (one HomeData), so the data passes straight through.
  const tui = require('../../lib/tui')
  if (tui.useInk()) {
    const res = await tui.renderHomeIsland({
      signedIn,
      data,
      plainColor: Boolean(process.env.NO_COLOR),
      ascii: tui.computeAscii(),
      version: this.config.version,
    })
    if (res.status === 'exit') {
      await this.exit(0)
      return
    }
    if (res.status === 'action') {
      await this.config.runCommand(res.commandId, res.argv)
      await this.exit(0)
      return
    }
    // status === 'fallback' → continue to the clack dashboard.
  }

  this.log(`\n${renderHome(data, signedIn)}\n`)

  const choice = await ui.select<string>({
    message: 'What would you like to do?',
    initialValue: signedIn ? 'setup' : 'login',
    options: [
      { value: 'setup', label: 'Set up Byte', hint: 'guided' },
      { value: 'providers:add', label: 'Connect a provider' },
      { value: 'keys:create', label: 'Create a Byte key' },
      { value: 'integrate', label: 'Connect a tool' },
      { value: 'run', label: 'Run a test prompt' },
      { value: 'compare', label: 'Compare direct vs Byte', hint: 'prove the win' },
      { value: 'usage', label: 'View usage' },
      { value: signedIn ? 'logout' : 'login', label: signedIn ? 'Sign out' : 'Sign in' },
      { value: 'exit', label: 'Exit' },
    ],
  })

  if (choice === 'exit') {
    await ui.outro('Bye.')
    await this.exit(0)
    return
  }

  let cmdId = choice
  let cmdArgv: string[] = []
  if (choice === 'run') {
    const prompt = await ui.text({ message: 'Prompt', placeholder: 'hello from byte', defaultValue: 'hello from byte' })
    cmdId = 'run'
    cmdArgv = [prompt || 'hello from byte']
  } else if (choice === 'compare') {
    const prompt = await ui.text({ message: 'Prompt to compare', placeholder: 'Summarize the latest changes', defaultValue: 'Summarize the latest changes' })
    cmdId = 'compare'
    cmdArgv = [prompt || 'Summarize the latest changes']
  } else if (choice === 'keys:create') {
    const name = await ui.text({ message: 'Key name', defaultValue: 'cli' })
    cmdArgv = [name || 'cli']
  }

  await this.config.runCommand(cmdId, cmdArgv)
  await this.exit(0)
}

export default hook
