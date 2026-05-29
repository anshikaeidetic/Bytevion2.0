// Interactive only when both ends are a real terminal, not in CI, and not opted out.
// Machines (pipes, CI, --json) must never get a prompt or a menu — they fall back to
// flags or oclif's normal help/error path.
export function interactive(): boolean {
  return (
    Boolean(process.stdin.isTTY && process.stdout.isTTY) &&
    !process.env.CI &&
    process.env.BYTE_NO_MENU !== '1'
  )
}
