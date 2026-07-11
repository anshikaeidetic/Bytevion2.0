# Byte console

The web app is the operator console for Byte. It connects providers, scopes client keys to one harness and model, runs exact-endpoint proof matrices, and renders per-request evidence.

## Stack

- Next.js App Router with React and TypeScript in strict mode.
- Tailwind CSS v4, configured in `src/app/globals.css` (there is no separate Tailwind config file).
- An in-house component kit in `src/components/ui/primitives.tsx`. Theming is handled by `next-themes`; icons come from a single icon set.

Versions are pinned in `apps/web/package.json`. The scripts are `dev`, `build`, `start`, and `check` (lint).

## Structure

The console uses the App Router under `src/`.

| Path | Purpose |
|---|---|
| `app/layout.tsx` | Root layout, theme provider, metadata. |
| `app/(main)/*` | Authenticated screens, wrapped in `AppShell`. |
| `app/login` | Sign in and sign up. |
| `app/healthz` | Liveness probe. |
| `components/app-shell.tsx` | Auth gate, sidebar, and the health strip. |
| `features/*` | Screen implementations. |
| `lib/api.ts` | The `ByteAPI` client, the single place HTTP, streaming, and socket calls are made. |
| `lib/types.ts` | Shared TypeScript types. |

Screens: dashboard, setup, integrations, models, keys, chat, compare, code assist, requests, operations, MCP, and settings.

| Screen | What it shows |
|---|---|
| Dashboard | Build, operate, and verify panels with cost movement and the next recommended action. |
| Setup | Provider intake, same-endpoint diagnostics, and pricing refresh. |
| Integrations | Searchable setup and downloadable configuration for all registered harnesses. |
| Models | The workspace model inventory with enablement and verified pricing. |
| Keys | Harness- and model-scoped API keys: create, reveal once, rotate, revoke. |
| Chat | Streaming chat with per-message Byte evidence. |
| Compare | Same-endpoint direct and Byte lanes with cost, latency, and quality deltas. |
| Code Assist | Streamed code help with an optional sandbox run. |
| Requests | The filterable request log with per-request evidence and diagnostics. |
| Operations | Readiness, exact gate coverage, proof samples, batch, and diagnostics. |
| MCP | Byte-hosted MCP servers and tool diagnostics. |
| Settings | Account, members and roles, sessions, multi-factor, and retention. |

## Talking to the API

All calls go through `ByteAPI` in `lib/api.ts`. The base URL resolves from `NEXT_PUBLIC_BYTE_API_URL` in the browser, falling back to the page origin, and REST calls are prefixed `/api/v1`.

Authentication is cookie-plus-token. `AppShell` exchanges the httponly refresh cookie for a short-lived access token on mount and on an interval, then loads the current user; an unauthenticated visitor is redirected to login. The access token lives in memory for the page session and is not persisted to local storage. Streaming screens (chat, compare, code assist) read server-sent events; a live socket carries health and request updates.

## Configuration

- `NEXT_PUBLIC_BYTE_API_URL`: the API base URL the browser calls. When the console and the API are served from different hosts, the API host must be reachable from the browser and allowed by the console's content-security policy in `next.config.ts`.

`next.config.ts` sets the security response headers (content-security policy, frame options, referrer policy, permissions policy, and HSTS). `eslint.config.mjs` composes the Next.js core-web-vitals and TypeScript rule sets.

## Running

```
npm --prefix apps/web install
npm run dev:web      # 127.0.0.1:3000
npm run build:web    # production build
npm run check:web    # lint
```
