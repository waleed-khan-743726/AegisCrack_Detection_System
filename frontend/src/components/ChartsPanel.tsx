import type { AnalysisResult, CrackClass } from '../types'
import { Panel } from './Panel'
import { ClassificationChart } from './ClassificationChart'
import { LengthDistributionChart } from './LengthDistributionChart'
import { classificationColor, classificationLabel } from '../classification'

const ORDER: CrackClass[] = ['microcrack', 'hairline', 'fine', 'macro']

function ClassificationLegend() {
  return (
    <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1.5">
      {ORDER.map((cls) => (
        <div key={cls} className="flex items-center gap-1.5 text-xs" style={{ color: 'var(--text-secondary)' }}>
          <span className="h-2 w-2 rounded-full" style={{ backgroundColor: classificationColor(cls) }} />
          {classificationLabel(cls)}
        </div>
      ))}
    </div>
  )
}

export function ChartsPanel({ result }: { result: AnalysisResult }) {
  const calibrated = result.calibration.px_per_mm !== null

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
      <Panel title="Classification breakdown" subtitle="Crack count by severity class">
        <ClassificationChart counts={result.classification_counts} />
        <ClassificationLegend />
      </Panel>
      <Panel title="Length distribution" subtitle={`Each detected crack, longest first (${calibrated ? 'mm' : 'px'})`}>
        <LengthDistributionChart cracks={result.cracks} calibrated={calibrated} />
        <ClassificationLegend />
      </Panel>
    </div>
  )
}
