import { describe, expect, it } from 'vitest'
import { duplicateDisplayState, DUPLICATE_PAGE_SIZE, visibleDuplicateGroups } from './duplicatePresentation'

describe('duplicate presentation', () => {
  it('shows loading and errors before treating a result as empty', () => {
    expect(duplicateDisplayState(true, false, 0)).toBe('loading')
    expect(duplicateDisplayState(false, true, 0)).toBe('error')
    expect(duplicateDisplayState(false, false, 0)).toBe('empty')
    expect(duplicateDisplayState(false, false, 1)).toBe('results')
  })
  it('renders groups in batches', () => {
    const groups = Array.from({ length: 25 }, (_, i) => i)
    expect(visibleDuplicateGroups(groups, DUPLICATE_PAGE_SIZE)).toEqual(groups.slice(0, 12))
    expect(visibleDuplicateGroups(groups, DUPLICATE_PAGE_SIZE * 2)).toHaveLength(24)
  })
})
