import { Hook } from '@oclif/core'

import { getProfile, profileName } from '../../lib/config'
import { getToken } from '../../lib/credentials'
import { interactive } from '../../lib/tty'
import * as ui from '../../lib/ui'

// oclif runs init hooks before it would print help. Bare `byte` (no command) in a real
// terminal opens an interactive home menu; anything else (a command, a pipe, CI, --help)
// returns and lets oclif behave normally.
const hook: Hook<'init'> = async function (opts) {
  if (opts.id !== undefined) return
  const argv = opts.argv ?? []
  if (argv.length > 0) return
  if (!interactive()) return

  const profile = profileName()
  const prof = getProfile(profile)
  const signedIn = Boolean(getToken(profile))
  const status = signedIn ? ui.theme.muted(`signed in · ${prof.email ?? prof.org_name ?? profile}`) : ui.theme.muted('not signed in')

  await ui.intro(`${ui.banner()}   ${status}`)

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
