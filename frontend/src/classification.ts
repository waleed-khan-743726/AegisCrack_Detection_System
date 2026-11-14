import type { CrackClass } from './types'

const CLASS_META: Record<CrackClass, { label: string; color: string }> = {
  microcrack: { label: 'Microcrack', color: 'var(--status-good)' },
  hairline: { label: 'Hairline', color: 'var(--status-warning)' },
  fine: { label: 'Fine', color: 'var(--status-serious)' },
  macro: { label: 'Macro', color: 'var(--status-critical)' },
}

export function classificationColor(classification: CrackClass): string {
  return CLASS_META[classification].color
}

export function classificationLabel(classification: CrackClass): string {
  return CLASS_META[classification].label
}
