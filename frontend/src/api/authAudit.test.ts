import { afterEach, expect, it, vi } from 'vitest'
import { authApi } from './auth'

afterEach(() => vi.unstubAllGlobals())

it('passes audit actor, action, time range and pagination filters', async () => {
  const fetchMock = vi.fn().mockResolvedValue({ ok: true, status: 200, json: async () => ({ items: [], total: 0, page: 2, page_size: 25 }) })
  vi.stubGlobal('fetch', fetchMock)
  await authApi.listAuditEvents({ action: 'task.', actor: 'operator', start: '2026-01-01T00:00:00Z', end: '2026-12-31T23:59:59Z', page: 2, pageSize: 25 })
  const url = new URL(fetchMock.mock.calls[0][0], 'http://localhost')
  expect(Object.fromEntries(url.searchParams)).toEqual({ action: 'task.', actor: 'operator', start: '2026-01-01T00:00:00Z', end: '2026-12-31T23:59:59Z', page: '2', page_size: '25' })
})
