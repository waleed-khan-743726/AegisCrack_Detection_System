import { useState } from 'react'
import { imageVariantUrl } from '../api'
import type { ImageVariant } from '../types'
import { Panel } from './Panel'

const VARIANTS: { id: ImageVariant; label: string; description: string }[] = [
  { id: 'original', label: 'Original', description: 'As uploaded' },
  { id: 'enhanced', label: 'Enhanced', description: 'CLAHE-enhanced preprocessing input' },
  { id: 'mask', label: 'Mask', description: 'Binary segmentation mask' },
  { id: 'overlay', label: 'Overlay', description: 'Detected cracks over the original' },
  { id: 'heatmap', label: 'Heatmap', description: 'Model confidence per pixel' },
  { id: 'skeleton', label: 'Skeleton', description: 'Centerline topology' },
]

interface ImageViewerProps {
  analysisId: string
}

export function ImageViewer({ analysisId }: ImageViewerProps) {
  const [active, setActive] = useState<ImageVariant>('overlay')
  const [compare, setCompare] = useState(false)

  return (
    <Panel
      title="Image views"
      subtitle="Original, enhanced, and derived analysis renders"
      action={
        <button
          type="button"
          onClick={() => setCompare((c) => !c)}
          className="rounded-md border px-3 py-1.5 text-xs font-medium"
          style={{ borderColor: 'var(--border-hairline)', color: 'var(--text-secondary)' }}
        >
          {compare ? 'Single view' : 'Compare all'}
        </button>
      }
    >
      <div className="mb-4 flex flex-wrap gap-1.5">
        {VARIANTS.map((v) => (
          <button
            key={v.id}
            type="button"
            onClick={() => setActive(v.id)}
            className="rounded-md px-3 py-1.5 text-xs font-medium transition-colors"
            style={
              active === v.id && !compare
                ? { backgroundColor: 'var(--accent)', color: 'white' }
                : { backgroundColor: 'var(--surface-2)', color: 'var(--text-secondary)' }
            }
          >
            {v.label}
          </button>
        ))}
      </div>

      {compare ? (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
          {VARIANTS.map((v) => (
            <figure key={v.id} className="overflow-hidden rounded-md border" style={{ borderColor: 'var(--border-hairline)' }}>
              <div className="flex items-center justify-center" style={{ backgroundColor: 'var(--surface-2)' }}>
                <img
                  src={imageVariantUrl(analysisId, v.id)}
                  alt={v.label}
                  className="h-40 w-full object-contain"
                  loading="lazy"
                />
              </div>
              <figcaption
                className="border-t px-2 py-1.5 text-xs font-medium"
                style={{ borderColor: 'var(--border-hairline)', color: 'var(--text-secondary)' }}
              >
                {v.label}
              </figcaption>
            </figure>
          ))}
        </div>
      ) : (
        <figure className="overflow-hidden rounded-md border" style={{ borderColor: 'var(--border-hairline)' }}>
          <div className="flex items-center justify-center" style={{ backgroundColor: 'var(--surface-2)' }}>
            <img
              key={active}
              src={imageVariantUrl(analysisId, active)}
              alt={VARIANTS.find((v) => v.id === active)?.label}
              className="max-h-[32rem] w-full object-contain"
            />
          </div>
          <figcaption
            className="border-t px-3 py-2 text-xs"
            style={{ borderColor: 'var(--border-hairline)', color: 'var(--text-muted)' }}
          >
            {VARIANTS.find((v) => v.id === active)?.description}
          </figcaption>
        </figure>
      )}
    </Panel>
  )
}
