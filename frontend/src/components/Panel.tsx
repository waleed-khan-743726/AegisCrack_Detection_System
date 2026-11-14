import type { ReactNode } from 'react'

interface PanelProps {
  title: string
  subtitle?: string
  action?: ReactNode
  children: ReactNode
  className?: string
}

export function Panel({ title, subtitle, action, children, className }: PanelProps) {
  return (
    <section
      className={'rounded-lg border ' + (className ?? '')}
      style={{ backgroundColor: 'var(--surface-1)', borderColor: 'var(--border-hairline)' }}
    >
      <header
        className="flex items-center justify-between gap-3 border-b px-5 py-3.5"
        style={{ borderColor: 'var(--border-hairline)' }}
      >
        <div>
          <h2 className="text-sm font-semibold tracking-wide" style={{ color: 'var(--text-primary)' }}>
            {title}
          </h2>
          {subtitle ? (
            <p className="mt-0.5 text-xs" style={{ color: 'var(--text-muted)' }}>
              {subtitle}
            </p>
          ) : null}
        </div>
        {action}
      </header>
      <div className="p-5">{children}</div>
    </section>
  )
}
