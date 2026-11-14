import type { AnalysisResult } from '../types'
import { Panel } from './Panel'

interface StatisticsPanelProps {
  result: AnalysisResult
}

interface Stat {
  label: string
  value: string
  hint?: string
}

function formatNumber(value: number, decimals = 1): string {
  return value.toLocaleString(undefined, { minimumFractionDigits: decimals, maximumFractionDigits: decimals })
}

function StatCard({ stat }: { stat: Stat }) {
  return (
    <div className="rounded-md border px-4 py-3" style={{ borderColor: 'var(--border-hairline)', backgroundColor: 'var(--surface-2)' }}>
      <p className="text-xs" style={{ color: 'var(--text-muted)' }}>
        {stat.label}
      </p>
      <p className="tabular mt-1 text-lg font-semibold" style={{ color: 'var(--text-primary)' }}>
        {stat.value}
      </p>
      {stat.hint ? (
        <p className="mt-0.5 text-xs" style={{ color: 'var(--text-secondary)' }}>
          {stat.hint}
        </p>
      ) : null}
    </div>
  )
}

export function StatisticsPanel({ result }: StatisticsPanelProps) {
  const calibrated = result.calibration.px_per_mm !== null
  const largestCrack = result.cracks.find((c) => c.length_px === result.largest_crack_length_px)

  const stats: Stat[] = [
    { label: 'Crack count', value: String(result.crack_count) },
    {
      label: 'Total length',
      value: calibrated && result.total_length_mm !== null
        ? `${formatNumber(result.total_length_mm)} mm`
        : `${formatNumber(result.total_length_px)} px`,
      hint: calibrated ? `${formatNumber(result.total_length_px)} px` : undefined,
    },
    {
      label: 'Average width',
      value: calibrated && result.average_width_mm !== null
        ? `${formatNumber(result.average_width_mm, 2)} mm`
        : `${formatNumber(result.average_width_px, 2)} px`,
      hint: calibrated ? `${formatNumber(result.average_width_px, 2)} px` : undefined,
    },
    {
      label: 'Max width',
      value: calibrated && result.max_width_mm !== null
        ? `${formatNumber(result.max_width_mm, 2)} mm`
        : `${formatNumber(result.max_width_px, 2)} px`,
      hint: calibrated ? `${formatNumber(result.max_width_px, 2)} px` : undefined,
    },
    { label: 'Coverage', value: `${formatNumber(result.coverage_percentage, 2)} %` },
    { label: 'Branch count', value: String(result.branch_count) },
    {
      label: 'Crack density',
      value: calibrated && result.crack_density_per_mm2 !== null
        ? `${formatNumber(result.crack_density_per_mm2, 5)} /mm²`
        : 'Uncalibrated',
    },
    { label: 'Mean orientation', value: `${formatNumber(result.orientation_stats.mean_angle_deg)}° ± ${formatNumber(result.orientation_stats.std_angle_deg)}°` },
    { label: 'Model confidence', value: `${formatNumber(result.model_confidence * 100, 1)} %` },
    { label: 'Inference time', value: `${formatNumber(result.inference_time_ms, 0)} ms` },
    { label: 'Image size', value: `${result.image_width_px} × ${result.image_height_px} px` },
    {
      label: 'Largest crack',
      value: calibrated && largestCrack?.length_mm != null
        ? `${formatNumber(largestCrack.length_mm)} mm`
        : `${formatNumber(result.largest_crack_length_px)} px`,
      hint: calibrated && largestCrack?.length_mm != null ? `${formatNumber(result.largest_crack_length_px)} px` : undefined,
    },
  ]

  return (
    <Panel
      title="Statistics"
      subtitle={calibrated ? `Calibrated at ${formatNumber(result.calibration.px_per_mm ?? 0, 3)} px/mm` : 'Uncalibrated — pixel measurements only'}
    >
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
        {stats.map((s) => (
          <StatCard key={s.label} stat={s} />
        ))}
      </div>
    </Panel>
  )
}
