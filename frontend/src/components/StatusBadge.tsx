import type { CrackClass } from '../types'
import { classificationColor, classificationLabel } from '../classification'

export function StatusBadge({ classification }: { classification: CrackClass }) {
  const color = classificationColor(classification)
  return (
    <span
      className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium"
      style={{
        color: 'var(--text-primary)',
        border: `1px solid ${color}`,
        backgroundColor: 'color-mix(in srgb, ' + color + ' 14%, transparent)',
      }}
    >
      <span className="h-2 w-2 shrink-0 rounded-full" style={{ backgroundColor: color }} aria-hidden="true" />
      {classificationLabel(classification)}
    </span>
  )
}
