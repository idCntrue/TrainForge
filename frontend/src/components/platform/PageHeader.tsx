import type { ReactNode } from 'react'

export function PageHeader({ title, description, actions }: { title: string; description: string; actions?: ReactNode }) {
  return (
    <header className="platform-page-header">
      <div><h1>{title}</h1><p>{description}</p></div>
      {actions && <div className="platform-page-actions">{actions}</div>}
    </header>
  )
}
