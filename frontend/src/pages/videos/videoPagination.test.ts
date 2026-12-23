import { afterEach, describe, expect, it, vi } from 'vitest'
import { createRequestGate, resetPageForFilter, scheduleSearch } from './videoPagination'

describe('video pagination request handling', () => {
  afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals() })

  it('rejects older responses and invalidates requests on unmount', () => {
    const gate = createRequestGate()
    const first = gate.start()
    const second = gate.start()
    expect(gate.isCurrent(first)).toBe(false)
    expect(gate.isCurrent(second)).toBe(true)
    gate.invalidate()
    expect(gate.isCurrent(second)).toBe(false)
  })

  it('returns to page one when a filter is applied', () => {
    let page = 4
    let stage = 'all'
    resetPageForFilter((value) => { page = value }, () => { stage = 'ready' })
    expect({ page, stage }).toEqual({ page: 1, stage: 'ready' })
  })

  it('debounces search changes by 300 ms', () => {
    vi.useFakeTimers()
    vi.stubGlobal('window', globalThis)
    const apply = vi.fn()
    const cancel = scheduleSearch('first', apply)
    vi.advanceTimersByTime(200)
    cancel()
    scheduleSearch('second', apply)
    vi.advanceTimersByTime(299)
    expect(apply).not.toHaveBeenCalled()
    vi.advanceTimersByTime(1)
    expect(apply).toHaveBeenCalledOnce()
    expect(apply).toHaveBeenCalledWith('second')
  })
})
