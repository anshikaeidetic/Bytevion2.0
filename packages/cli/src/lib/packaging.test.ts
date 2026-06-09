import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdtempSync, mkdirSync, rmSync, writeFileSync, existsSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { test } from 'node:test'

// BV-067: supply-chain / packaging hygiene of the published CLI.
//   - the published dist must NOT ship compiled *.test.* or *.fixtures.test.* files (a config.test.js
//     writes sample SECRET/PFX fixtures — bloat + fixture-shape disclosure).
//   - the worst caret deps are narrowed (no major-spanning ^ on the heavy react/ink/oclif subtrees).
// BV-069 (packaging half): -v and `version` are wired as version flags so the muscle-memory aliases work.

const pkg = require('../../package.json') as Record<string, any>

test('package.json narrows the heavy runtime deps away from major-spanning carets (BV-067)', () => {
  const deps = pkg.dependencies as Record<string, string>
  // The big subtrees must be minor-locked (~) so a surprise minor bump can't pull in new code.
  for (const name of ['react', 'ink', '@oclif/core']) {
    const range = deps[name]
    assert.ok(range, `${name} is a dependency`)
    assert.ok(range.startsWith('~'), `${name} range ${range} is minor-locked (~), not a wide caret`)
  }
  // No runtime dep keeps a bare major-only caret like ^4.0.0 / ^19.0.0.
  for (const [name, range] of Object.entries(deps)) {
    assert.ok(!/^\^\d+\.0\.0$/.test(range), `${name} (${range}) is not a bare ^MAJOR.0.0 caret`)
  }
})

test('package.json devDeps are also pinned tighter than a major-spanning caret (BV-067)', () => {
  const dev = pkg.devDependencies as Record<string, string>
  for (const name of ['typescript', 'oclif', 'tsx']) {
    assert.ok(dev[name]?.startsWith('~'), `${name} (${dev[name]}) is minor-locked`)
  }
})

test('the pack pipeline prunes test/fixture artifacts from dist before publish (BV-067)', () => {
  // prepack must build AND prune so the packed tarball (files: ["/dist", ...]) excludes tests.
  assert.match(String(pkg.scripts.prepack), /prune:dist/)
  assert.ok(pkg.scripts['prune:dist'], 'a prune:dist script exists')
})

test('prune:dist actually deletes compiled *.test.* and *.fixtures.test.* but keeps real code', () => {
  // Run the REAL prune:dist script (via `npm run`, so we exercise exactly what publish runs) against
  // a throwaway dist tree. We point npm at this package's scripts but cwd into the temp dir so the
  // script's hardcoded 'dist' resolves inside the sandbox, never the project's real dist.
  const work = mkdtempSync(path.join(tmpdir(), 'byte-prune-'))
  try {
    const dist = path.join(work, 'dist')
    mkdirSync(path.join(dist, 'commands', 'keys'), { recursive: true })
    // shipped artifacts that MUST survive
    const keep = [
      path.join(dist, 'commands', 'keys', 'create.js'),
      path.join(dist, 'commands', 'keys', 'create.d.ts'),
      path.join(dist, 'index.js'),
    ]
    // test/fixture artifacts that MUST be pruned
    const drop = [
      path.join(dist, 'commands', 'keys', 'commands.test.js'),
      path.join(dist, 'commands', 'keys', 'commands.test.d.ts'),
      path.join(dist, 'commands', 'keys', 'commands.test.js.map'),
      path.join(dist, 'integrate.fixtures.test.js'),
    ]
    for (const f of [...keep, ...drop]) writeFileSync(f, '// x')

    // Run the prune body directly with node -e. We read the body from package.json and unwrap the
    // surrounding double quotes; JSON parsing already turned the \\ escapes back into single
    // backslashes, so the string is a ready-to-run program (no manual unescaping needed).
    const raw = String(pkg.scripts['prune:dist'])
    const body = raw.slice(raw.indexOf('"') + 1, raw.lastIndexOf('"'))
    execFileSync(process.execPath, ['-e', body], { cwd: work })

    for (const f of keep) assert.ok(existsSync(f), `${path.basename(f)} (real code) survived the prune`)
    for (const f of drop) assert.ok(!existsSync(f), `${path.basename(f)} (test artifact) was pruned`)
  } finally {
    rmSync(work, { recursive: true, force: true })
  }
})

test('-v and `version` are wired as version flags so the aliases work (BV-069 packaging half)', () => {
  const flags = pkg.oclif?.additionalVersionFlags as string[] | undefined
  assert.ok(Array.isArray(flags), 'oclif.additionalVersionFlags is configured')
  assert.ok(flags!.includes('-v'), '-v is a version alias')
  assert.ok(flags!.includes('version'), '`version` is a version alias')
})

test('the published files list still ships dist + bin + manifest (no accidental narrowing)', () => {
  const files = pkg.files as string[]
  assert.ok(files.includes('/dist'))
  assert.ok(files.includes('/bin'))
  assert.ok(files.includes('/oclif.manifest.json'))
})
