import { Bar, BarChart, CartesianGrid, Cell, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { ClassificationCounts, CrackClass } from '../types'
import { classificationColor, classificationLabel } from '../classification'
import { ChartTooltip } from './ChartTooltip'

interface ClassificationChartProps {
  counts: ClassificationCounts
}

const ORDER: CrackClass[] = ['microcrack', 'hairline', 'fine', 'macro']

export function ClassificationChart({ counts }: ClassificationChartProps) {
  const data = ORDER.map((cls) => ({ classification: cls, label: classificationLabel(cls), count: counts[cls] }))
  const total = data.reduce((sum, d) => sum + d.count, 0)

  return (
    <div className="h-64">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 16, right: 12, bottom: 0, left: 0 }} barCategoryGap="28%">
          <CartesianGrid stroke="var(--gridline)" vertical={false} />
          <XAxis
            dataKey="label"
            tickLine={false}
            axisLine={{ stroke: 'var(--baseline)' }}
            tick={{ fill: 'var(--text-muted)', fontSize: 12 }}
          />
          <YAxis
            allowDecimals={false}
            tickLine={false}
            axisLine={false}
            tick={{ fill: 'var(--text-muted)', fontSize: 12 }}
            width={28}
          />
          <Tooltip
            cursor={{ fill: 'var(--surface-2)' }}
            content={({ active, payload }) =>
              active && payload?.length ? (
                <ChartTooltip
                  rows={[{ label: payload[0].payload.label, value: `${payload[0].value} crack${payload[0].value === 1 ? '' : 's'}` }]}
                />
              ) : null
            }
          />
          <Bar dataKey="count" radius={[4, 4, 0, 0]} maxBarSize={56}>
            {data.map((d) => (
              <Cell key={d.classification} fill={classificationColor(d.classification)} />
            ))}
            <LabelList
              dataKey="count"
              position="top"
              formatter={(value: unknown) => (total > 0 && typeof value === 'number' ? String(value) : '')}
              style={{ fill: 'var(--text-secondary)', fontSize: 12 }}
            />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}
