import { BaseCommand } from '../base'
import { getByteKey, getToken } from '../lib/credentials'

interface Check {
  name: string
  ok: boolean
  detail: string
}

export default class Doctor extends BaseCommand {
  static description = 'Check connectivity, auth, provider, and gateway health in one shot.'

  async run(): Promise<unknown> {
    const { flags } = await this.parse(Doctor)
    const profile = this.profileFrom(flags)
    const api = this.api(flags)
    const checks: Check[] = []
    const base = this.baseUrlFrom(flags)
    checks.push({ name: 'API base URL', ok: true, detail: base })

    try {
      const h: any = await api.health()
      checks.push({ name: 'API reachable', ok: true, detail: String(h.status ?? 'ok') })
    } catch (err: any) {
      checks.push({ name: 'API reachable', ok: false, detail: err?.message ?? 'unreachable' })
    }

    const token = getToken(profile)
    if (token) {
      try {
        const me: any = await api.me()
        checks.push({ name: 'Authenticated', ok: true, detail: `${me.user?.email} / ${me.org?.name}` })
      } catch (err: any) {
        checks.push({ name: 'Authenticated', ok: false, detail: err?.message ?? 'invalid token' })
      }

      try {
        const p: any = await api.providersList()
        const n = (p.connections ?? p ?? []).length
        checks.push({ name: 'Provider configured', ok: n > 0, detail: `${n} connection(s)` })
      } catch (err: any) {
        checks.push({ name: 'Provider configured', ok: false, detail: err?.message ?? 'error' })
      }
    } else {
      checks.push({ name: 'Authenticated', ok: false, detail: 'no token — run `byte login`' })
    }

    const key = getByteKey(profile)
    if (key) {
      try {
        await api.models(key)
        checks.push({ name: 'Gateway key valid', ok: true, detail: 'byte key accepted' })
      } catch (err: any) {
        checks.push({ name: 'Gateway key valid', ok: err?.status !== 401, detail: err?.message ?? 'error' })
      }
    } else {
      checks.push({ name: 'Gateway key', ok: false, detail: 'no Byte key — run `byte keys create`' })
    }

    const healthy = checks.every((c) => c.ok)
    if (!this.jsonEnabled()) {
      for (const c of checks) this.log(`${c.ok ? 'OK  ' : 'FAIL'} ${c.name}: ${c.detail}`)
    }
    if (!healthy) process.exitCode = 4
    return { healthy, checks }
  }
}
