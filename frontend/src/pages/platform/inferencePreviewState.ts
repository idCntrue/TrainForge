export function createPreviewRequestTracker() {
  let current = 0
  return {
    start: () => ++current,
    isCurrent: (id: number) => id === current,
    invalidate: () => { current += 1 },
  }
}
