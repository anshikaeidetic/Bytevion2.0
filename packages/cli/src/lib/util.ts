import { spawn } from 'node:child_process'
import * as readline from 'node:readline/promises'

export function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

export async function openBrowser(url: string): Promise<void> {
  const platform = process.platform
  if (platform === 'win32') {
    spawn('cmd', ['/c', 'start', '', url], { stdio: 'ignore', detached: true }).unref()
    return
  }
  const cmd = platform === 'darwin' ? 'open' : 'xdg-open'
  spawn(cmd, [url], { stdio: 'ignore', detached: true }).unref()
}

export async function prompt(question: string): Promise<string> {
  const rl = readline.createInterface({ input: process.stdin, output: process.stdout })
  try {
    const answer = await rl.question(question)
    return answer.trim()
  } finally {
    rl.close()
  }
}

// Byte codes for control keys (avoids embedding raw control characters).
const CR = 13
const LF = 10
const CTRL_C = 3
const BACKSPACE = 8
const DEL = 127

export async function promptHidden(question: string): Promise<string> {
  const stdin = process.stdin
  if (!stdin.isTTY) return prompt(question)
  process.stdout.write(question)
  return new Promise<string>((resolve) => {
    let input = ''
    stdin.resume()
    stdin.setRawMode(true)
    const onData = (chunk: Buffer): void => {
      const code = chunk[0]
      if (code === CR || code === LF) {
        stdin.setRawMode(false)
        stdin.pause()
        stdin.removeListener('data', onData)
        process.stdout.write('\n')
        resolve(input.trim())
      } else if (code === CTRL_C) {
        process.stdout.write('\n')
        process.exit(130)
      } else if (code === BACKSPACE || code === DEL) {
        input = input.slice(0, -1)
      } else {
        input += chunk.toString('utf8')
      }
    }

    stdin.on('data', onData)
  })
}
