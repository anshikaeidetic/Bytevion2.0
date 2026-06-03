# Contributing to Byte

This is a monorepo. The control plane and gateway are in `apps/api`, the operator console is in `apps/web`, the streaming sidecar is in `engines/byte-gateway`, and the terminal client is in `packages/cli`. Each has its own README. Start with the root `README.md` for setup and the service map.

## Environment

Follow the getting-started section in the root `README.md`: install the web dependencies, create a Python virtual environment and install the API requirements, and build the gateway sidecar. The API defaults to local SQLite, so a development workspace needs no external database.

## Branches and commits

- Develop on a feature branch. Do not push directly to the default branch.
- Keep commit subjects short, factual, and scoped to one logical change. The history prefixes subjects with `Byte:` and describes what changed, not how it felt.
- Regenerate baselines (coverage and quality) in the same commit as the change that moves them, so the diff explains the move.

## The check suite

Everything CI runs is available locally. The aggregate command is `npm run check`, which chains the gates below; `npm run check:full` adds the test suite and the coverage gate.

| Command | Gate |
|---|---|
| `npm run check:migrations` | Migration graph and schema drift. |
| `npm run check:api` | Every API source file compiles. |
| `npm run lint:python` | Ruff lint over `apps/api` and `scripts`. |
| `npm run check:web` | Console typecheck and lint. |
| `npm run quality:gate` | The deterministic code-quality ratchet. |
| `npm run security:audit` | Secret-surface and deploy-hardening scan. |
| `npm run test:api` | API test suite with coverage. |
| `npm run coverage:gate` | Coverage regression ratchet. |
| `npm run validate:native-outcomes` | The measurement snapshot resolves to a real state. |
| `npm run brand:scan` | Provider-neutrality and the leak scan. |

Run `npm run check:full` before opening a pull request.

## Migrations

Alembic versions form a single linear chain. Filenames are `NNNN_*.py`, the `revision` equals the four-digit prefix, prefixes are contiguous, and there is exactly one base and one head. Do not create merge or branch revisions. Boolean columns use `sa.true()` or `sa.false()` for a server default rather than a string literal. `npm run check:migrations` enforces all of this statically, and also runs the chain into a throwaway database to check the ORM models against the migrated schema. On SQLite the app reconciles additive schema changes at startup, so local development rarely needs a manual migration step; managed PostgreSQL deployments run `alembic upgrade head` on start.

## Provider neutrality

The public product surface stays neutral: it does not name providers, models, or infrastructure that Byte sits in front of or runs on. `npm run brand:scan` enforces this across the surface (the root README, `apps/web`, `engines/byte-gateway`, `scripts`, `.env.example`, and `package.json`). The only documentation files allowed to name integration targets and identity providers are `SECURITY.md` and `packages/cli/README.md`, because the CLI has to tell users which tools and providers it can wire. Keep new docs on the neutral side of that line unless they are one of those two files.

## Quality and coverage ratchets

`quality:gate` and `coverage:gate` compare against committed baselines (`scripts/quality_baseline.json`, `scripts/coverage_baseline.json`). They are ratchets: a change may not add a new oversized or high-complexity item, grow an existing one, raise the tracked suppression or duplicate counts, or drop coverage past the allowed margin. When a move is intended, regenerate the baseline with the script's `--write-baseline` flag and commit it alongside the change.

## Tests

API tests live in `apps/api/tests` and run under pytest with branch coverage. New code under `apps/api` is expected to clear the coverage floor the gate enforces. Gateway tests run with `go test ./...` in `engines/byte-gateway`.

## Documentation

Documentation is part of the change, not an afterthought. Keep it accurate to the code: when behavior moves, move the docs in the same change. Write plainly and factually, the way the rest of these docs read. The root `README.md` is line-limited and quality-scanned like source, so keep it tight.
