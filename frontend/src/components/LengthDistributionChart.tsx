import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { DetectedCrack } from '../types'
import { classificationColor, classificationLabel } from '../classification'
import { ChartTooltip } from './ChartTooltip'

interface LengthDistributionChartProps {
  cracks: DetectedCrack[]
  calibrated: boolean
}

export function LengthDistributionChart({ cracks, calibrated }: LengthDistributionChartProps) {
  const unit = calibrated ? 'mm' : 'px'
  const data = [...cracks]
    .sort((a, b) => b.length_px - a.length_px)
    .map((c) => ({
      id: `#${c.id}`,
      length: calibrated && c.length_mm !== null ? c.length_mm : c.length_px,
      classification: c.classification,
    }))

  return (
    <div className="h-64">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 8, right: 12, bottom: 0, left: 0 }} barCategoryGap="20%">
          <CartesianGrid stroke="var(--gridline)" vertical={false} />
          <XAxis
            dataKey="id"
            tickLine={false}
            axisLine={{ stroke: 'var(--baseline)' }}
            tick={{ fill: 'var(--text-muted)', fontSize: 11 }}
            interval={data.length > 12 ? Math.ceil(data.length / 12) - 1 : 0}
          />
          <YAxis
            tickLine={false}
            axisLine={false}
            tick={{ fill: 'var(--text-muted)', fontSize: 12 }}
            width={40}
            label={{ value: unit, angle: -90, position: 'insideLeft', fill: 'var(--text-muted)', fontSize: 11 }}
          />
          <Tooltip
            cursor={{ fill: 'var(--surface-2)' }}
            content={({ active, payload }) =>
              active && payload?.length ? (
                <ChartTooltip
                  rows={[
                    {
                      label: `Crack ${payload[0].payload.id} — ${classificationLabel(payload[0].payload.classification)}`,
                      value: `${(payload[0].value as number).toFixed(1)} ${unit}`,
                      color: classificationColor(payload[0].payload.classification),
                    },
                  ]}
                />
              ) : null
            }
          />
          <Bar dataKey="length" radius={[4, 4, 0, 0]} maxBarSize={24}>
            {data.map((d, i) => (
              <Cell key={i} fill={classificationColor(d.classification)} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}
