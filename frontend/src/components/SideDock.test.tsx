import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it, vi } from 'vitest'
import { SideDock } from './SideDock'
import { dockScrollDelta, revealDockItem } from './sideDockScroll'

describe('SideDock', () => {
  it('renders all administrator destinations inside the scrolling track and leaves status outside', () => {
    const html = renderToStaticMarkup(<SideDock activeView="help" onNavigate={vi.fn()} role="super_admin" healthOk />)
    expect(html).toContain('class="dock-items"><div class="dock-items-track">')
    expect(html).toContain('aria-label="工作台"')
    expect(html).toContain('aria-label="用户管理"')
    expect(html).toContain('aria-label="帮助中心" aria-current="page"')
    expect(html).toContain('</div></div><div class="dock-status is-ok"')
    expect((html.match(/class="dock-item"/g) ?? []).length).toBe(16)
  })
  it('omits user management for a non-administrator', () => {
    const html = renderToStaticMarkup(<SideDock activeView="dashboard" onNavigate={vi.fn()} role="member" healthOk />)
    expect(html).not.toContain('aria-label="用户管理"')
    expect((html.match(/class="dock-item"/g) ?? []).length).toBe(15)
  })
  it('calculates only the scroll needed to reveal a clipped item', () => {
    const bounds = { top: 100, bottom: 300 }
    expect(dockScrollDelta(bounds, { top: 120, bottom: 160 })).toBe(0)
    expect(dockScrollDelta(bounds, { top: 90, bottom: 130 })).toBe(-15)
    expect(dockScrollDelta(bounds, { top: 280, bottom: 320 })).toBe(25)
  })
  it('scrolls the dock element instead of using page-level scrollIntoView', () => {
    const scrollBy = vi.fn()
    const container = { getBoundingClientRect: () => ({ top: 100, bottom: 300 }), scrollBy } as unknown as HTMLElement
    const item = { getBoundingClientRect: () => ({ top: 290, bottom: 330 }) } as HTMLElement
    revealDockItem(container, item)
    expect(scrollBy).toHaveBeenCalledWith({ top: 35, behavior: 'auto' })
  })
})
