export const DUPLICATE_PAGE_SIZE = 12

export function visibleDuplicateGroups<T>(groups: T[], limit: number): T[] {
  return groups.slice(0, limit)
}

export function duplicateDisplayState(loading: boolean, error: boolean, count: number): 'loading' | 'error' | 'empty' | 'results' {
  if (loading) return 'loading'
  if (error) return 'error'
  return count === 0 ? 'empty' : 'results'
}
