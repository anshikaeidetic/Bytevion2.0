import assert from 'node:assert/strict'
import { test } from 'node:test'

import { renderTable } from './output'

// U: renderTable falls back to a tab-separated layout for machines/legacy terminals
// (NO_COLOR / BYTE_PLAIN / a non-TTY stdout) so `keys list | grep` and `> file` stay parseable,
// while an interactive colour terminal keeps the cli-table3 grid. The `plain` arg lets a test
// force a mode without touching the real environment.

test('renderTable(plain) emits a tab-separated header + rows (no box-drawing characters)', () => {
  const out = renderTable(['Id', 'Name', 'Cost'], [[1, 'alpha', '$0.10'], [2, 'beta', null]], true)
  const lines = out.split('\n')
  assert.equal(lines[0], 'Id\tName\tCost')
  assert.equal(lines[1], '1\talpha\t$0.10')
  // null/undefined cells collapse to an empty field (trailing tab preserved for column count).
  assert.equal(lines[2], '2\tbeta\t')
  // No unicode/ascii table borders in plain mode.
  assert.doesNotMatch(out, /[─│┌┐└┘├┤┬┴┼+|]/)
})

test('renderTable(plain) flattens embedded tabs/newlines so a record never spills', () => {
  const out = renderTable(['Col'], [['a\tb\nc']], true)
  const lines = out.split('\n')
  assert.equal(lines.length, 2, 'one header + one row line, no spill')
  assert.equal(lines[1], 'a b c')
})

test('renderTable(false) keeps the cli-table3 grid (interactive terminal)', () => {
  const out = renderTable(['Id', 'Name'], [[1, 'alpha']], false)
  // The grid uses box-drawing borders.
  assert.match(out, /[─│┌┐└┘]/)
  assert.match(out, /alpha/)
})

test('renderTable defaults to plain when stdout is not a TTY (the piped case)', () => {
  // Simulate a pipe: process.stdout.isTTY is undefined/false when redirected. The test runner
  // already runs without a TTY, so the default path should pick TSV here.
  const descriptor = Object.getOwnPropertyDescriptor(process.stdout, 'isTTY')
  try {
    Object.defineProperty(process.stdout, 'isTTY', { value: false, configurable: true })
    delete process.env.NO_COLOR
    delete process.env.BYTE_PLAIN
    const out = renderTable(['A'], [['x']])
    assert.equal(out.split('\n')[0], 'A', 'non-TTY stdout yields TSV by default')
  } finally {
    if (descriptor) Object.defineProperty(process.stdout, 'isTTY', descriptor)
  }
})

test('renderTable honors NO_COLOR / BYTE_PLAIN for the plain default even on a TTY', () => {
  const descriptor = Object.getOwnPropertyDescriptor(process.stdout, 'isTTY')
  const savedNoColor = process.env.NO_COLOR
  try {
    Object.defineProperty(process.stdout, 'isTTY', { value: true, configurable: true })
    process.env.NO_COLOR = '1'
    const out = renderTable(['A'], [['x']])
    assert.equal(out.split('\n')[0], 'A', 'NO_COLOR forces TSV')
  } finally {
    if (descriptor) Object.defineProperty(process.stdout, 'isTTY', descriptor)
    if (savedNoColor === undefined) delete process.env.NO_COLOR
    else process.env.NO_COLOR = savedNoColor
  }
})
