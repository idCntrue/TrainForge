import { useEffect, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { Activity } from 'lucide-react'
import { revealDockItem } from './sideDockScroll'

import {
  dashboardNavigationItem,
  helpNavigationItem,
  navigationGroups,
  userManagementNavigationItem,
  type NavigationItem,
  type ViewKey,
} from '../navigation'

interface SideDockProps {
  activeView: ViewKey
  onNavigate: (view: ViewKey) => void
  role?: string
  healthOk: boolean
  /** Brand block rendered by App so the shell keeps one source of truth. */
  children?: ReactNode
}

export function SideDock({ activeView, onNavigate, role, healthOk, children }: SideDockProps) {
  // 提示层挂在 body 上：图标列表在窄屏时可滚动，节点内的浮层会被裁掉。
  const [hovered, setHovered] = useState<{ label: string; top: number } | null>(null)
  const itemsRef = useRef<HTMLDivElement>(null)
  const hoveredRef = useRef<{ element: HTMLElement; label: string } | null>(null)
  useEffect(() => {
    const container = itemsRef.current
    const current = container?.querySelector<HTMLElement>('[aria-current="page"]')
    if (container && current) revealDockItem(container, current)
  }, [activeView, role])
  const groups = navigationGroups.map((group) => ({
    ...group,
    // 用户管理是平台配置，只有超管才看得到，挂在「系统管理」组末尾。
    items: group.key === 'operations' && role === 'super_admin'
      ? [...group.items, userManagementNavigationItem]
      : group.items,
  }))

  const showTip = (element: HTMLElement, label: string) => {
    hoveredRef.current = { element, label }
    const rect = element.getBoundingClientRect()
    setHovered({ label, top: rect.top + rect.height / 2 })
  }
  const hideTip = () => { hoveredRef.current = null; setHovered(null) }
  const updateTip = () => {
    const hoveredItem = hoveredRef.current
    const container = itemsRef.current
    if (!hoveredItem || !container) return
    const rect = hoveredItem.element.getBoundingClientRect()
    const bounds = container.getBoundingClientRect()
    if (rect.bottom <= bounds.top || rect.top >= bounds.bottom) { hideTip(); return }
    setHovered({ label: hoveredItem.label, top: rect.top + rect.height / 2 })
  }

  const item = (navigationItem: NavigationItem) => (
    <button
      key={navigationItem.key}
      type="button"
      className="dock-item"
      aria-label={navigationItem.label}
      aria-current={activeView === navigationItem.key ? 'page' : undefined}
      onClick={() => onNavigate(navigationItem.key)}
      onMouseEnter={(event) => showTip(event.currentTarget, navigationItem.label)}
      onMouseLeave={hideTip}
      onFocus={(event) => { if (itemsRef.current) revealDockItem(itemsRef.current, event.currentTarget); showTip(event.currentTarget, navigationItem.label) }}
      onBlur={hideTip}
    >
      <span className="dock-icon">{navigationItem.icon}</span>
    </button>
  )

  const items: ReactNode[] = [item(dashboardNavigationItem)]
  for (const group of groups) {
    items.push(<span key={`divider-${group.key}`} className="dock-divider" aria-hidden="true" />)
    for (const navigationItem of group.items) items.push(item(navigationItem))
  }
  items.push(<span key="divider-help" className="dock-divider" aria-hidden="true" />)
  items.push(item(helpNavigationItem))

  return (
    <nav className="side-dock" aria-label="主导航">
      <div className="dock-brand">{children}</div>
      <div className="dock-items" ref={itemsRef} onScroll={updateTip}><div className="dock-items-track">{items}</div></div>
      <div className={`dock-status ${healthOk ? 'is-ok' : 'is-down'}`} aria-label={healthOk ? '服务正常' : '连接断开'}>
        <Activity size={16} />
        <span className="dock-tip" role="tooltip">{healthOk ? '服务正常' : '连接断开'}</span>
      </div>
      {hovered && createPortal(
        <div className="dock-tip dock-tip-floating" role="tooltip" style={{ top: hovered.top }}>
          {hovered.label}
        </div>,
        document.body,
      )}
    </nav>
  )
}
