import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it, vi } from 'vitest'
import { InferenceBulkActions } from './InferenceBulkActions'

describe('inference history bulk actions', () => {
  it('only displays controls for a selection and switches archive action', () => {
    const props = { onAction: vi.fn(), onClear: vi.fn() }
    expect(renderToStaticMarkup(<InferenceBulkActions {...props} count={0} archived={false} />)).toBe('')
    const normal = renderToStaticMarkup(<InferenceBulkActions {...props} count={2} archived={false} />)
    expect(normal).toContain('已选 2 条')
    expect(normal).toMatch(/归\s*档/)
    expect(normal).toMatch(/删\s*除/)
    const archived = renderToStaticMarkup(<InferenceBulkActions {...props} count={1} archived />)
    expect(archived).toContain('取消归档')
  })
})
