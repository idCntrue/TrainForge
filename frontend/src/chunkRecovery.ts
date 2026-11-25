// A redeploy replaces every content-hashed chunk filename. A tab that was
// opened before the deploy keeps asking for the old names; nginx answers 404
// for them (never index.html, see docker/nginx.conf), the lazy route import
// rejects, and without recovery the user is left on a blank page.

export const CHUNK_RELOAD_STORAGE_KEY = 'tf:chunk-reload-at'

// Long enough that a reload has picked up a new index.html, short enough that
// a genuinely broken deploy does not turn into a reload loop.
export const CHUNK_RELOAD_WINDOW_MS = 30_000

const CHUNK_ERROR_PATTERN =
  /Failed to fetch dynamically imported module|Importing a module script failed|error loading dynamically imported module|ChunkLoadError|Loading chunk \S+ failed/i

export function isChunkLoadError(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error ?? '')
  return CHUNK_ERROR_PATTERN.test(message)
}

export function shouldReloadForChunkError(now: number, lastReloadAt: number | null): boolean {
  if (lastReloadAt === null || Number.isNaN(lastReloadAt)) return true
  return now - lastReloadAt > CHUNK_RELOAD_WINDOW_MS
}

function readLastReloadAt(): number | null {
  try {
    const raw = window.sessionStorage.getItem(CHUNK_RELOAD_STORAGE_KEY)
    if (!raw) return null
    const value = Number(raw)
    return Number.isFinite(value) ? value : null
  } catch {
    return null
  }
}

function writeLastReloadAt(at: number): void {
  try {
    window.sessionStorage.setItem(CHUNK_RELOAD_STORAGE_KEY, String(at))
  } catch {
    // Storage can be unavailable (private mode, blocked cookies); reloading
    // once is still better than staying on a blank page.
  }
}

/**
 * Reload the page once when Vite reports that a preloaded/dynamic chunk could
 * not be fetched, which after a redeploy means this tab is running stale HTML.
 */
export function installChunkReloadHandler(): void {
  if (typeof window === 'undefined') return
  window.addEventListener('vite:preloadError', (event) => {
    event.preventDefault()
    const now = Date.now()
    if (!shouldReloadForChunkError(now, readLastReloadAt())) return
    writeLastReloadAt(now)
    window.location.reload()
  })
}
