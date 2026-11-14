import { imageVariantUrl } from '../api'
import type { AnalysisResult } from '../types'
import { Panel } from './Panel'

interface HistoryPanelProps {
  analyses: AnalysisResult[]
  activeId: string | null
  fileNames: Record<string, string>
  onSelect: (id: string) => void
}

export function HistoryPanel({ analyses, activeId, fileNames, onSelect }: HistoryPanelProps) {
  if (analyses.length === 0) return null

  return (
    <Panel title="History" subtitle="Analyses run this session — click to revisit">
      <div className="flex gap-3 overflow-x-auto pb-1">
        {analyses.map((a) => {
          const id = a.image_filename
          const active = id === activeId
          return (
            <button
              key={id}
              type="button"
              onClick={() => onSelect(id)}
              className="flex w-32 shrink-0 flex-col overflow-hidden rounded-md border text-left transition-shadow"
              style={{
                borderColor: active ? 'var(--accent)' : 'var(--border-hairline)',
                boxShadow: active ? '0 0 0 2px var(--accent) inset' : 'none',
                backgroundColor: 'var(--surface-2)',
              }}
            >
              <img src={imageVariantUrl(id, 'overlay')} alt="" className="h-20 w-full object-cover" loading="lazy" />
              <div className="px-2 py-1.5">
                <p className="truncate text-xs font-medium" style={{ color: 'var(--text-primary)' }}>
                  {fileNames[id] ?? 'Analysis'}
                </p>
                <p className="text-xs" style={{ color: 'var(--text-muted)' }}>
                  {a.crack_count} crack{a.crack_count === 1 ? '' : 's'}
                </p>
              </div>
            </button>
          )
        })}
      </div>
    </Panel>
  )
}
