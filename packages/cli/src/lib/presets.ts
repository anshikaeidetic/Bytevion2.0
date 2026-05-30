// The optimization modes a Byte org can run in, in plain language. `value` matches the
// backend `default_mode`; order is the recommended order (maximum first).
export interface PresetCard {
  value: string
  label: string
  hint: string
  blurb: string
}

export const PRESET_CARDS: PresetCard[] = [
  {
    value: 'maximum',
    label: 'Maximum — everything on (recommended)',
    hint: 'best savings + quality',
    blurb: 'Every production-safe optimization runs on every request: full caching, compression, routing, and quality guards.',
  },
  {
    value: 'max_savings',
    label: 'Maximum savings',
    hint: 'cheapest',
    blurb: 'Leans hardest on caching, compression, and cheaper routing to cut spend the most.',
  },
  {
    value: 'balanced',
    label: 'Balanced',
    hint: 'savings + speed',
    blurb: 'A middle ground: strong savings without the deepest latency-adding passes.',
  },
  {
    value: 'lowest_latency',
    label: 'Lowest latency',
    hint: 'fastest',
    blurb: 'Skips the heavier passes so responses come back as fast as possible.',
  },
  {
    value: 'reliability_first',
    label: 'Reliability first',
    hint: 'most robust',
    blurb: 'Prioritizes verification, repair, and fallbacks over maximum savings.',
  },
]

export const PRESET_VALUES = PRESET_CARDS.map((c) => c.value)

export function presetCard(value: string): PresetCard | undefined {
  return PRESET_CARDS.find((c) => c.value === value)
}
