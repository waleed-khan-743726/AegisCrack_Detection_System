import { useMemo, useState } from 'react'
import type { DetectedCrack } from '../types'
import { Panel } from './Panel'
import { StatusBadge } from './StatusBadge'

interface CrackTableProps {
  cracks: DetectedCrack[]
  calibrated: boolean
}

type SortKey = 'id' | 'length' | 'width' | 'orientation' | 'classification'
type SortDirection = 'asc' | 'desc'

function lengthOf(crack: DetectedCrack, calibrated: boolean): number {
  return calibrated && crack.length_mm !== null ? crack.length_mm : crack.length_px
}

function widthOf(crack: DetectedCrack, calibrated: boolean): number {
  return calibrated && crack.average_width_mm !== null ? crack.average_width_mm : crack.average_width_px
}

export function CrackTable({ cracks, calibrated }: CrackTableProps) {
  const [sortKey, setSortKey] = useState<SortKey>('id')
  const [sortDir, setSortDir] = useState<SortDirection>('asc')

  const sorted = useMemo(() => {
    const copy = [...cracks]
    copy.sort((a, b) => {
      let diff = 0
      switch (sortKey) {
        case 'id':
          diff = a.id - b.id
          break
        case 'length':
          diff = lengthOf(a, calibrated) - lengthOf(b, calibrated)
          break
        case 'width':
          diff = widthOf(a, calibrated) - widthOf(b, calibrated)
          break
        case 'orientation':
          diff = a.orientation_deg - b.orientation_deg
          break
        case 'classification':
          diff = a.classification.localeCompare(b.classification)
          break
      }
      return sortDir === 'asc' ? diff : -diff
    })
    return copy
  }, [cracks, sortKey, sortDir, calibrated])

  const toggleSort = (key: SortKey) => {
    if (key === sortKey) {
      setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'))
    } else {
      setSortKey(key)
      setSortDir('asc')
    }
  }

  const unit = calibrated ? 'mm' : 'px'

  const headers: { key: SortKey; label: string }[] = [
    { key: 'id', label: 'ID' },
    { key: 'classification', label: 'Classification' },
    { key: 'length', label: `Length (${unit})` },
    { key: 'width', label: `Avg width (${unit})` },
    { key: 'orientation', label: 'Orientation' },
  ]

  return (
    <Panel title="Detected cracks" subtitle={`${cracks.length} crack${cracks.length === 1 ? '' : 's'} detected — click a column to sort`}>
      {cracks.length === 0 ? (
        <p className="py-6 text-center text-sm" style={{ color: 'var(--text-muted)' }}>
          No cracks detected in this image.
        </p>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-sm">
            <thead>
              <tr>
                {headers.map((h) => (
                  <th
                    key={h.key}
                    onClick={() => toggleSort(h.key)}
                    className="cursor-pointer select-none whitespace-nowrap border-b px-3 py-2 text-left text-xs font-semibold"
                    style={{ borderColor: 'var(--border-hairline)', color: 'var(--text-secondary)' }}
                  >
                    {h.label}
                    {sortKey === h.key ? (sortDir === 'asc' ? ' ↑' : ' ↓') : ''}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {sorted.map((crack) => (
                <tr key={crack.id} className="border-b" style={{ borderColor: 'var(--border-hairline)' }}>
                  <td className="tabular px-3 py-2" style={{ color: 'var(--text-primary)' }}>
                    {crack.id}
                  </td>
                  <td className="px-3 py-2">
                    <StatusBadge classification={crack.classification} />
                  </td>
                  <td className="tabular px-3 py-2" style={{ color: 'var(--text-primary)' }}>
                    {lengthOf(crack, calibrated).toFixed(calibrated ? 1 : 1)}
                  </td>
                  <td className="tabular px-3 py-2" style={{ color: 'var(--text-primary)' }}>
                    {widthOf(crack, calibrated).toFixed(2)}
                  </td>
                  <td className="tabular px-3 py-2" style={{ color: 'var(--text-primary)' }}>
                    {crack.orientation_deg.toFixed(1)}°
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  )
}
