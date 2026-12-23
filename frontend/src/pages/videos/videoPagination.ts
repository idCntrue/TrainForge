export function createRequestGate() {
  let version = 0
  return {
    start: () => ++version,
    invalidate: () => { version += 1 },
    isCurrent: (request: number) => request === version,
  }
}

export function scheduleSearch(value: string, apply: (value: string) => void): () => void {
  const timer = window.setTimeout(() => apply(value), 300)
  return () => window.clearTimeout(timer)
}

export function resetPageForFilter(setPage: (page: number) => void, apply: () => void): void {
  setPage(1)
  apply()
}
