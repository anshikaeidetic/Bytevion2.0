#!/usr/bin/env node

// CommonJS entry. @oclif/core ships as ESM, so load it via dynamic import.
;(async () => {
  const { execute } = await import('@oclif/core')
  await execute({ dir: __dirname })
})()
