import { useCallback, useRef, useState } from 'react'
import { Panel } from './Panel'

interface UploadPanelProps {
  onAnalyze: (file: File, pxPerMm: number | null) => void
  isAnalyzing: boolean
  disabled: boolean
  disabledReason?: string
}

export function UploadPanel({ onAnalyze, isAnalyzing, disabled, disabledReason }: UploadPanelProps) {
  const [file, setFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [pxPerMm, setPxPerMm] = useState('')
  const [isDragging, setIsDragging] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)

  const selectFile = useCallback((next: File | null) => {
    setFile(next)
    setPreviewUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev)
      return next ? URL.createObjectURL(next) : null
    })
  }, [])

  const handleDrop = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    setIsDragging(false)
    const dropped = event.dataTransfer.files?.[0]
    if (dropped && dropped.type.startsWith('image/')) selectFile(dropped)
  }

  const parsedPxPerMm = pxPerMm.trim() === '' ? null : Number(pxPerMm)
  const calibrationValid = parsedPxPerMm === null || (Number.isFinite(parsedPxPerMm) && parsedPxPerMm > 0)

  return (
    <Panel title="Upload image" subtitle="Drag and drop, or browse for a concrete surface image">
      <div className="space-y-4">
        <div
          onDragOver={(e) => {
            e.preventDefault()
            setIsDragging(true)
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          onClick={() => inputRef.current?.click()}
          className="flex min-h-40 cursor-pointer flex-col items-center justify-center gap-2 rounded-md border-2 border-dashed px-4 py-6 text-center transition-colors"
          style={{
            borderColor: isDragging ? 'var(--accent)' : 'var(--baseline)',
            backgroundColor: isDragging ? 'color-mix(in srgb, var(--accent) 8%, transparent)' : 'var(--surface-2)',
          }}
        >
          {previewUrl ? (
            <img src={previewUrl} alt="Selected preview" className="max-h-40 rounded object-contain" />
          ) : (
            <>
              <span className="text-sm font-medium" style={{ color: 'var(--text-primary)' }}>
                Drop an image here or click to browse
              </span>
              <span className="text-xs" style={{ color: 'var(--text-muted)' }}>
                JPG, PNG — a single concrete surface photo
              </span>
            </>
          )}
          <input
            ref={inputRef}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => selectFile(e.target.files?.[0] ?? null)}
          />
        </div>

        {file ? (
          <p className="truncate text-xs" style={{ color: 'var(--text-secondary)' }}>
            Selected: <span className="tabular">{file.name}</span> ({(file.size / 1024).toFixed(0)} KB)
          </p>
        ) : null}

        <div>
          <label className="mb-1 block text-xs font-medium" style={{ color: 'var(--text-secondary)' }}>
            Calibration — pixels per millimetre (optional)
          </label>
          <input
            type="number"
            min="0"
            step="0.01"
            value={pxPerMm}
            onChange={(e) => setPxPerMm(e.target.value)}
            placeholder="e.g. 5.0"
            className="w-full rounded-md border px-3 py-2 text-sm outline-none focus:ring-2"
            style={{
              backgroundColor: 'var(--surface-2)',
              borderColor: calibrationValid ? 'var(--border-hairline)' : 'var(--status-critical)',
              color: 'var(--text-primary)',
            }}
          />
          {!calibrationValid ? (
            <p className="mt-1 text-xs" style={{ color: 'var(--status-critical)' }}>
              Enter a positive number, or leave blank for pixel-only measurements.
            </p>
          ) : (
            <p className="mt-1 text-xs" style={{ color: 'var(--text-muted)' }}>
              Leave blank to report measurements in pixels only. Can be set later too.
            </p>
          )}
        </div>

        {disabled && disabledReason ? (
          <p
            className="rounded-md border px-3 py-2 text-xs"
            style={{ borderColor: 'var(--status-critical)', color: 'var(--status-critical)' }}
          >
            {disabledReason}
          </p>
        ) : null}

        <button
          type="button"
          disabled={!file || isAnalyzing || disabled || !calibrationValid}
          onClick={() => file && onAnalyze(file, parsedPxPerMm)}
          className="flex w-full items-center justify-center gap-2 rounded-md px-4 py-2.5 text-sm font-semibold text-white transition-opacity disabled:cursor-not-allowed disabled:opacity-40"
          style={{ backgroundColor: 'var(--accent)' }}
        >
          {isAnalyzing ? (
            <>
              <svg className="h-4 w-4 animate-spin" viewBox="0 0 24 24" fill="none">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z" />
              </svg>
              Analyzing…
            </>
          ) : (
            'Analyze image'
          )}
        </button>
      </div>
    </Panel>
  )
}
