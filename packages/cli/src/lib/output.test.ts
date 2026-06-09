import assert from 'node:assert/strict'
import { test } from 'node:test'

import { fmtBucket, fmtNum, fmtUsd, pct, pctFromPercent, pctFromRatio, renderTable } from './output'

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

// --- fmtUsd: ONE shared money formatter; sign BEFORE $; sub-cent sentinel (BV-059/023/071) ---

test('fmtUsd puts the sign BEFORE the $ and never renders a negative zero (BV-023)', () => {
  // a real positive cost: 4 decimals below $1, 2 at/above $1
  assert.equal(fmtUsd(0.0123), '$0.0123')
  assert.equal(fmtUsd(1.5), '$1.50')
  assert.equal(fmtUsd(12.5), '$12.50')
  // BV-023: a negative renders "-$..." (sign before $), NEVER "$-..."
  assert.equal(fmtUsd(-0.0123), '-$0.0123')
  assert.equal(fmtUsd(-1.5), '-$1.50')
  assert.ok(!fmtUsd(-0.0123).startsWith('$-'))
  // exact zero is a plain "$0.0000" (never a stray sign), incl. a -0 input
  assert.equal(fmtUsd(0), '$0.0000')
  assert.equal(fmtUsd(-0), '$0.0000')
  // non-numeric -> dash
  assert.equal(fmtUsd('nope'), '-')
})

test('fmtUsd shows a sub-cent sentinel for a tiny-but-nonzero spend, not a free-looking $0.0000 (BV-071)', () => {
  // BV-071: a non-zero cost below the 4-decimal floor used to print "$0.0000" (looks free).
  assert.equal(fmtUsd(0.000012), '<$0.0001')
  assert.equal(fmtUsd(0.00009), '<$0.0001')
  // a tiny negative keeps the sign-before-$ shape with the sentinel
  assert.equal(fmtUsd(-0.000012), '-<$0.0001')
  // exactly at the floor is a real number, not the sentinel
  assert.equal(fmtUsd(0.0001), '$0.0001')
  // the sentinel greps cleanly (ASCII '<', '$', digits): no negative-zero, no unicode
  assert.doesNotMatch(fmtUsd(0.000012), /\$-|−/)
})

// --- pctFromRatio / pctFromPercent: explicit, unambiguous on negatives (BV-046) ---

test('pctFromRatio always scales a fraction by 100, including negatives (BV-046)', () => {
  assert.equal(pctFromRatio(0.43), '43.0%')
  assert.equal(pctFromRatio(-0.43), '-43.0%')
  assert.equal(pctFromRatio(1), '100.0%')
  assert.equal(pctFromRatio(0), '0.0%')
  assert.equal(pctFromRatio('x'), '-')
})

test('pctFromPercent passes an already-percent value through unscaled, incl. negatives (BV-046)', () => {
  // BV-046: an already-percent -43.3 must read "-43.3%", never "-4330%". The old n<=1 heuristic
  // was ambiguous here; the explicit helper removes the guess.
  assert.equal(pctFromPercent(-43.3), '-43.3%')
  assert.equal(pctFromPercent(43.3), '43.3%')
  assert.equal(pctFromPercent(0), '0.0%')
  assert.equal(pctFromPercent('x'), '-')
})

test('pct() delegates to the ratio formatter (back-compat for fraction callers)', () => {
  assert.equal(pct(0.5), '50.0%')
  assert.equal(pct(-0.43), '-43.0%')
})

// --- fmtNum: B/T tiers so a huge count is readable (BV-071) ---

test('fmtNum adds B and T tiers and keeps the K/M tiers (BV-071)', () => {
  assert.equal(fmtNum(950), '950')
  assert.equal(fmtNum(1500), '1.5K')
  assert.equal(fmtNum(1_500_000), '1.5M')
  assert.equal(fmtNum(2_300_000_000), '2.3B')
  assert.equal(fmtNum(4_100_000_000_000), '4.1T')
  // BV-071: a huge count no longer falls back to an unreadable "...M"; it caps at the T tier.
  assert.equal(fmtNum(1e21), '1000000000.0T')
  assert.ok(!fmtNum(1e21).endsWith('M'))
  assert.equal(fmtNum('x'), '-')
})

// --- fmtBucket: parse with Date, real minute, explicit UTC label (BV-064) ---

test('fmtBucket renders the REAL minute and labels UTC, not a pinned :00 (BV-064)', () => {
  // BV-064: the old slicer pinned the minute to ":00". The real minute must show.
  assert.equal(fmtBucket('2026-05-30T14:37:00Z'), 'May 30 14:37 UTC')
  assert.equal(fmtBucket('2026-01-02T09:05:00Z'), 'Jan 2 09:05 UTC')
  // a date-only bucket keeps the "Mon DD" form (no time, no zone label)
  assert.equal(fmtBucket('2026-05-30'), 'May 30')
  // a non-UTC offset is normalized to UTC and labeled so the zone is never silent:
  // 14:37+05:30 == 09:07Z
  assert.equal(fmtBucket('2026-05-30T14:37:00+05:30'), 'May 30 09:07 UTC')
  // garbage passes through; non-string -> dash
  assert.equal(fmtBucket('not-a-date'), 'not-a-date')
  assert.equal(fmtBucket(42), '-')
})
