import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { AUTH_EXPIRED_EVENT, apiRequest, refreshSession } from './client'

interface FakeResponseInit {
  status?: number
  detail?: Record<string, unknown> | null
}

function jsonResponse({ status = 200, detail = null }: FakeResponseInit = {}) {
  const body = detail === null ? {} : { detail }
  return {
    ok: status >= 200 && status < 300,
    status,
    json: () => Promise.resolve(body),
    clone() {
      return this
    },
  } as unknown as Response
}

let dispatched: CustomEvent[] = []

beforeEach(() => {
  dispatched = []
  vi.stubGlobal('window', {
    dispatchEvent: (event: CustomEvent) => {
      dispatched.push(event)
      return true
    },
  })
})

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('apiRequest authentication handling', () => {
  it('does not try to refresh a session that was revoked elsewhere', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValue(jsonResponse({ status: 401, detail: { code: 'session_revoked' } }))
    vi.stubGlobal('fetch', fetchMock)

    const response = await apiRequest('/tasks')

    expect(response.status).toBe(401)
    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(dispatched).toHaveLength(1)
    expect(dispatched[0].type).toBe(AUTH_EXPIRED_EVENT)
    expect((dispatched[0].detail as { code: string }).code).toBe('session_revoked')
  })

  it('refreshes once and replays the original request', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(jsonResponse({ status: 401, detail: { code: 'access_expired' } }))
      .mockResolvedValueOnce(jsonResponse({ status: 200 }))
      .mockResolvedValueOnce(jsonResponse({ status: 200 }))
    vi.stubGlobal('fetch', fetchMock)

    const response = await apiRequest('/tasks')

    expect(response.status).toBe(200)
    expect(fetchMock).toHaveBeenCalledTimes(3)
    expect(fetchMock.mock.calls[1][0]).toBe('/api/auth/refresh')
    expect(fetchMock.mock.calls[2][0]).toBe('/api/tasks')
    expect(dispatched).toHaveLength(0)
  })

  it('signals expiry when the retried request is rejected again', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(jsonResponse({ status: 401, detail: { code: 'access_expired' } }))
      .mockResolvedValueOnce(jsonResponse({ status: 200 }))
      .mockResolvedValueOnce(jsonResponse({ status: 401, detail: { code: 'session_revoked' } }))
    vi.stubGlobal('fetch', fetchMock)

    const response = await apiRequest('/tasks')

    expect(response.status).toBe(401)
    expect(dispatched).toHaveLength(1)
    expect((dispatched[0].detail as { code: string }).code).toBe('session_revoked')
  })

  it('does not sign the user out when the retry only needs a password change', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(jsonResponse({ status: 401, detail: { code: 'access_expired' } }))
      .mockResolvedValueOnce(jsonResponse({ status: 200 }))
      .mockResolvedValueOnce(jsonResponse({ status: 401, detail: { code: 'password_change_required' } }))
    vi.stubGlobal('fetch', fetchMock)

    const response = await apiRequest('/tasks')

    expect(response.status).toBe(401)
    expect(dispatched).toHaveLength(0)
  })

  it('signals expiry when the refresh itself fails', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(jsonResponse({ status: 401, detail: { code: 'access_expired' } }))
      .mockResolvedValueOnce(jsonResponse({ status: 401, detail: { code: 'session_expired' } }))
    vi.stubGlobal('fetch', fetchMock)

    const response = await apiRequest('/tasks')

    expect(response.status).toBe(401)
    expect(dispatched).toHaveLength(1)
  })

  it('shares a single refresh between concurrent 401 responses', async () => {
    let resolveRefresh: (value: Response) => void = () => {}
    const refreshPromise = new Promise<Response>((resolve) => {
      resolveRefresh = resolve
    })
    const seen = new Map<string, number>()
    const fetchMock = vi.fn((url: string) => {
      if (String(url).endsWith('/auth/refresh')) return refreshPromise
      const attempt = (seen.get(url) ?? 0) + 1
      seen.set(url, attempt)
      if (attempt === 1) {
        return Promise.resolve(jsonResponse({ status: 401, detail: { code: 'access_expired' } }))
      }
      return Promise.resolve(jsonResponse({ status: 200 }))
    })
    vi.stubGlobal('fetch', fetchMock)

    const first = apiRequest('/tasks')
    const second = apiRequest('/models')
    await Promise.resolve()
    await Promise.resolve()
    resolveRefresh(jsonResponse({ status: 200 }))
    await Promise.all([first, second])

    const refreshCalls = fetchMock.mock.calls.filter(([url]) => String(url).endsWith('/auth/refresh'))
    expect(refreshCalls).toHaveLength(1)
    expect(dispatched).toHaveLength(0)
  })
})

describe('refreshSession', () => {
  it('returns false instead of throwing when the network fails', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new Error('offline')))

    await expect(refreshSession()).resolves.toBe(false)
  })
})
