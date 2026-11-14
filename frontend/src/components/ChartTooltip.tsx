interface ChartTooltipRow {
  label: string
  value: string
  color?: string
}

export function ChartTooltip({ rows }: { rows: ChartTooltipRow[] }) {
  return (
    <div
      className="rounded-md border px-3 py-2 text-xs shadow-sm"
      style={{ backgroundColor: 'var(--surface-1)', borderColor: 'var(--border-hairline)' }}
    >
      {rows.map((row) => (
        <div key={row.label} className="flex items-center gap-2 whitespace-nowrap">
          {row.color ? <span className="h-2 w-2 rounded-full" style={{ backgroundColor: row.color }} /> : null}
          <span style={{ color: 'var(--text-secondary)' }}>{row.label}</span>
          <span className="tabular ml-auto font-medium" style={{ color: 'var(--text-primary)' }}>
            {row.value}
          </span>
        </div>
      ))}
    </div>
  )
}
