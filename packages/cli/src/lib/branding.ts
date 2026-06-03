import pc from 'picocolors'

// The Byte text signature: a dim `›b_` prompt glyph followed by BYTE stepped across a
// cyan→blue ramp (picocolors has no true gradient, so we color the letters one at a time).
// Degrades to plain `›b_ BYTE` under NO_COLOR/BYTE_PLAIN. Shared by the setup banner
// (lib/ui.ts) and the home dashboard (lib/home.ts) so the two stay byte-identical; the Ink
// renderer (tui/components/Brand.tsx) is the separate full-screen equivalent.
export function wordmark(): string {
  const plain = Boolean(process.env.NO_COLOR) || process.env.BYTE_PLAIN === '1'
  const mark = `${pc.dim('›')}${pc.bold(pc.cyanBright('b'))}${pc.dim('_')}`
  if (plain) return `${mark} BYTE`
  const ramp = [pc.cyanBright, pc.cyan, pc.blue, pc.blueBright]
  const name = 'BYTE'
    .split('')
    .map((ch, i) => pc.bold(ramp[i % ramp.length](ch)))
    .join('')
  return `${mark}  ${name}`
}
