/** Reveal an item by scrolling only the dock, never its page ancestors. */
export function dockScrollDelta(container: { top: number; bottom: number }, item: { top: number; bottom: number }, inset = 5): number {
  if (item.top < container.top + inset) return item.top - container.top - inset
  if (item.bottom > container.bottom - inset) return item.bottom - container.bottom + inset
  return 0
}

export function revealDockItem(container: HTMLElement, item: HTMLElement): void {
  const delta = dockScrollDelta(container.getBoundingClientRect(), item.getBoundingClientRect())
  if (delta) container.scrollBy({ top: delta, behavior: 'auto' })
}
