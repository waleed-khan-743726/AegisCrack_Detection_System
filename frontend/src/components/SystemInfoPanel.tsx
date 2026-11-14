import { useEffect, useState } from 'react'
import { getSystemInfo } from '../api'
import type { SystemInfo } from '../types'

export function SystemInfoPanel() {
  const [info, setInfo] = useState<SystemInfo | null>(null)
  const [expanded, setExpanded] = useState(false)
  const [error, setError] = useState(false)

  useEffect(() => {
    getSystemInfo()
      .then(setInfo)
      .catch(() => setError(true))
  }, [])

  return (
    <footer
      className="mt-8 border-t"
      style={{ borderColor: 'var(--border-hairline)', backgroundColor: 'var(--surface-1)' }}
    >
      <div className="mx-auto max-w-7xl px-4 py-3 sm:px-6">
        <button
          type="button"
          onClick={() => setExpanded((e) => !e)}
          className="flex w-full items-center justify-between gap-3 text-left"
        >
          <div className="flex items-center gap-2 text-xs">
            <span
              className="h-2 w-2 rounded-full"
              style={{ backgroundColor: error ? 'var(--status-critical)' : info?.offline ? 'var(--status-good)' : 'var(--status-warning)' }}
            />
            <span style={{ color: 'var(--text-secondary)' }}>
              {error
                ? 'System information unavailable'
                : info
                  ? `${info.offline ? 'Confirmed offline operation' : 'Network mode'} · Model ${info.model_loaded ? 'loaded' : 'not loaded'} · ${info.platform}`
                  : 'Checking system status…'}
            </span>
          </div>
          <span className="text-xs" style={{ color: 'var(--text-muted)' }}>
            {expanded ? 'Hide details' : 'Show details'}
          </span>
        </button>

        {expanded && info ? (
          <dl className="mt-3 grid grid-cols-2 gap-x-6 gap-y-2 text-xs sm:grid-cols-4">
            {[
              ['Offline mode', info.offline ? 'Yes' : 'No'],
              ['Model loaded', info.model_loaded ? 'Yes' : 'No'],
              ['Architecture', info.model_config.architecture ?? '—'],
              ['Preprocessing', info.model_config.preprocessing_pipeline ?? '—'],
              ['Image size', info.model_config.image_size ? `${info.model_config.image_size}px` : '—'],
              ['Platform', info.platform],
              ['Python', info.python_version],
              ['ONNX Runtime', info.onnxruntime_version],
              ['Providers', info.onnx_providers_available.join(', ')],
            ].map(([label, value]) => (
              <div key={label}>
                <dt style={{ color: 'var(--text-muted)' }}>{label}</dt>
                <dd className="mt-0.5" style={{ color: 'var(--text-primary)' }}>
                  {value}
                </dd>
              </div>
            ))}
          </dl>
        ) : null}
      </div>
    </footer>
  )
}
