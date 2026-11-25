import { describe, expect, it } from 'vitest'

import { CHUNK_RELOAD_WINDOW_MS, isChunkLoadError, shouldReloadForChunkError } from './chunkRecovery'

describe('stale chunk recovery', () => {
  it('recognises the messages browsers and Vite produce for a missing chunk', () => {
    expect(
      isChunkLoadError(
        new TypeError('Failed to fetch dynamically imported module: https://host/assets/DashboardPage-C6W09OR1.js'),
      ),
    ).toBe(true)
    expect(isChunkLoadError(new Error('Importing a module script failed.'))).toBe(true)
    expect(isChunkLoadError(new Error('Loading chunk 42 failed.'))).toBe(true)
  })

  it('ignores unrelated failures so real bugs are not masked by a reload', () => {
    expect(isChunkLoadError(new Error('Request failed with status code 500'))).toBe(false)
    expect(isChunkLoadError(undefined)).toBe(false)
  })

  it('reloads once and then stays put inside the guard window', () => {
    expect(shouldReloadForChunkError(1_000_000, null)).toBe(true)
    expect(shouldReloadForChunkError(1_000_000, 1_000_000 - 5_000)).toBe(false)
    expect(shouldReloadForChunkError(1_000_000, 1_000_000 - CHUNK_RELOAD_WINDOW_MS - 1)).toBe(true)
  })

  it('treats a corrupted stored timestamp as a first occurrence', () => {
    expect(shouldReloadForChunkError(1_000_000, Number.NaN)).toBe(true)
  })
})
