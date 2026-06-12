import { render } from 'ink'
import React from 'react'

import { App } from './components/App.js'
import { Dash } from './components/Dash.js'
import { Home } from './components/Home.js'
import { UiApp } from './components/UiApp.js'
import type { DashIslandProps, DashResult, HomeIslandProps, HomeResult, UiIslandProps, UiResult, WizardIslandProps, WizardResult } from './contract.js'

// ESM island entry. The CJS bridge (src/lib/tui.ts) dynamic-imports this and calls renderHome /
// renderWizard. Each mounts an Ink root, resolves the result Promise when the component reports
// done/exit/cancel, then ALWAYS unmounts and restores the cursor in a finally so we never leave
// the terminal in raw mode or with a hidden cursor — even if rendering throws.

const SHOW_CURSOR = '\x1b[?25h'

export async function renderHome(props: HomeIslandProps): Promise<HomeResult> {
  let settled = false
  let resolve!: (r: HomeResult) => void
  const done = new Promise<HomeResult>((res) => {
    resolve = (r) => {
      if (!settled) {
        settled = true
        res(r)
      }
    }
  })

  const instance = render(
    React.createElement(Home, {
      signedIn: props.signedIn,
      data: props.data,
      ascii: props.ascii,
      plainColor: props.plainColor,
      version: props.version,
      onDone: resolve,
    }),
    { exitOnCtrlC: false },
  )

  try {
    // If Ink exits on its own (e.g. an unexpected unmount), fall back rather than hang.
    instance.waitUntilExit().then(() => resolve({ status: 'exit' }), () => resolve({ status: 'fallback' }))
    return await done
  } finally {
    instance.unmount()
    try {
      process.stdout.write(SHOW_CURSOR)
    } catch {
      /* stream may be closed */
    }
  }
}

export async function renderWizard(props: WizardIslandProps): Promise<WizardResult> {
  let settled = false
  let resolve!: (r: WizardResult) => void
  const done = new Promise<WizardResult>((res) => {
    resolve = (r) => {
      if (!settled) {
        settled = true
        res(r)
      }
    }
  })

  const instance = render(
    React.createElement(App, {
      plainColor: props.plainColor,
      ascii: props.ascii,
      version: props.version,
      initial: props.initial,
      ports: props.ports,
      providerPresets: props.providerPresets,
      presetCards: props.presetCards,
      onDone: resolve,
    }),
    { exitOnCtrlC: false },
  )

  try {
    instance.waitUntilExit().then(() => resolve({ status: 'cancelled' }), () => resolve({ status: 'fallback' }))
    return await done
  } finally {
    instance.unmount()
    try {
      process.stdout.write(SHOW_CURSOR)
    } catch {
      /* stream may be closed */
    }
  }
}

export async function renderUi(props: UiIslandProps): Promise<UiResult> {
  let settled = false
  let resolve!: (r: UiResult) => void
  const done = new Promise<UiResult>((res) => {
    resolve = (r) => {
      if (!settled) {
        settled = true
        res(r)
      }
    }
  })

  const instance = render(
    React.createElement(UiApp, {
      data: props.data,
      ports: props.ports,
      ascii: props.ascii,
      plainColor: props.plainColor,
      version: props.version,
      onDone: resolve,
    }),
    { exitOnCtrlC: false },
  )

  try {
    instance.waitUntilExit().then(() => resolve({ status: 'exit' }), () => resolve({ status: 'fallback' }))
    return await done
  } finally {
    instance.unmount()
    try {
      process.stdout.write(SHOW_CURSOR)
    } catch {
      /* stream may be closed */
    }
  }
}

export async function renderDash(props: DashIslandProps): Promise<DashResult> {
  let settled = false
  let resolve!: (r: DashResult) => void
  const done = new Promise<DashResult>((res) => {
    resolve = (r) => {
      if (!settled) {
        settled = true
        res(r)
      }
    }
  })

  const instance = render(
    React.createElement(Dash, {
      data: props.data,
      ports: props.ports,
      ascii: props.ascii,
      plainColor: props.plainColor,
      version: props.version,
      onDone: resolve,
    }),
    { exitOnCtrlC: false },
  )

  try {
    instance.waitUntilExit().then(() => resolve({ status: 'exit' }), () => resolve({ status: 'fallback' }))
    return await done
  } finally {
    instance.unmount()
    try {
      process.stdout.write(SHOW_CURSOR)
    } catch {
      /* stream may be closed */
    }
  }
}
