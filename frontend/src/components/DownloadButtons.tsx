import { useState } from 'react'
import { downloadReport } from '../api'
import type { ReportFormat } from '../types'
import { Panel } from './Panel'

interface DownloadButtonsProps {
  analysisId: string
}

const FORMATS: { id: ReportFormat; label: string; extension: string }[] = [
  { id: 'csv', label: 'CSV', extension: 'csv' },
  { id: 'excel', label: 'Excel', extension: 'xlsx' },
  { id: 'pdf', label: 'PDF report', extension: 'pdf' },
  { id: 'png', label: 'Overlay PNG', extension: 'png' },
]

export function DownloadButtons({ analysisId }: DownloadButtonsProps) {
  const [pending, setPending] = useState<ReportFormat | null>(null)
  const [error, setError] = useState<string | null>(null)

  const trigger = async (format: ReportFormat, extension: string) => {
    setPending(format)
    setError(null)
    try {
      await downloadReport(analysisId, format, `crack_report_${analysisId.slice(0, 8)}.${extension}`)
    } catch {
      setError('Download failed. Confirm the backend is reachable.')
    } finally {
      setPending(null)
    }
  }

  return (
    <Panel title="Export report" subtitle="Download analysis results in the format you need">
      <div className="flex flex-wrap gap-2">
        {FORMATS.map((f) => (
          <button
            key={f.id}
            type="button"
            disabled={pending !== null}
            onClick={() => trigger(f.id, f.extension)}
            className="rounded-md border px-4 py-2 text-sm font-medium disabled:cursor-not-allowed disabled:opacity-50"
            style={{ borderColor: 'var(--border-hairline)', color: 'var(--text-primary)', backgroundColor: 'var(--surface-2)' }}
          >
            {pending === f.id ? 'Preparing…' : f.label}
          </button>
        ))}
      </div>
      {error ? (
        <p className="mt-2 text-xs" style={{ color: 'var(--status-critical)' }}>
          {error}
        </p>
      ) : null}
    </Panel>
  )
}
