import { useState } from 'react'
import type { AnalysisResult } from '../types'
import { Panel } from './Panel'

interface CalibrationControlProps {
  result: AnalysisResult
  onRecalibrate: (pxPerMm: number | null) => Promise<void>
}

export function CalibrationControl({ result, onRecalibrate }: CalibrationControlProps) {
  const [value, setValue] = useState(result.calibration.px_per_mm !== null ? String(result.calibration.px_per_mm) : '')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const parsed = value.trim() === '' ? null : Number(value)
  const valid = parsed === null || (Number.isFinite(parsed) && parsed > 0)

  const apply = async () => {
    if (!valid) return
    setBusy(true)
    setError(null)
    try {
      await onRecalibrate(parsed)
    } catch {
      setError('Recalibration failed. Confirm the backend is reachable.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <Panel title="Calibration" subtitle="Recompute mm measurements from the existing mask, without re-analyzing">
      <div className="flex flex-wrap items-end gap-3">
        <div className="flex-1 min-w-[10rem]">
          <label className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>
            Pixels per millimetre
          </label>
          <input
            type="number"
            min="0"
            step="0.01"
            value={value}
            onChange={(e) => setValue(e.target.value)}
            placeholder="Uncalibrated"
            className="w-full rounded-md border px-3 py-2 text-sm outline-none"
            style={{
              backgroundColor: 'var(--surface-2)',
              borderColor: valid ? 'var(--border-hairline)' : 'var(--status-critical)',
              color: 'var(--text-primary)',
            }}
          />
        </div>
        <button
          type="button"
          disabled={busy || !valid}
          onClick={apply}
          className="rounded-md px-4 py-2 text-sm font-semibold text-white disabled:cursor-not-allowed disabled:opacity-40"
          style={{ backgroundColor: 'var(--accent)' }}
        >
          {busy ? 'Applying…' : 'Apply'}
        </button>
        <button
          type="button"
          disabled={busy || value === ''}
          onClick={() => {
            setValue('')
            void onRecalibrate(null)
          }}
          className="rounded-md border px-4 py-2 text-sm font-medium disabled:cursor-not-allowed disabled:opacity-40"
          style={{ borderColor: 'var(--border-hairline)', color: 'var(--text-secondary)' }}
        >
          Clear
        </button>
      </div>
      {error ? (
        <p className="mt-2 text-xs" style={{ color: 'var(--status-critical)' }}>
          {error}
        </p>
      ) : null}
    </Panel>
  )
}
