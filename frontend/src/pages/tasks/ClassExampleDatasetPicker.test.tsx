import { afterEach, describe, expect, it, vi } from 'vitest'
import { api, type DatasetReleaseSummary } from '../../api'
import { allowedDatasetImage, publishedTaskReleases } from './ClassExampleDatasetPicker'

describe('class example dataset selection', () => {
  afterEach(() => vi.unstubAllGlobals())
  it('limits releases to the current task and published versions, newest first', () => {
    const make = (id: string, task_id: string, status: string, created_at: string) => ({ id, task_id, status, created_at }) as DatasetReleaseSummary
    expect(publishedTaskReleases([make('old', 'a', 'published', '2025'), make('new', 'a', 'published', '2026'), make('draft', 'a', 'draft', '2027'), make('other', 'b', 'published', '2027')], 'a').map((item) => item.id)).toEqual(['new', 'old'])
  })
  it('rejects unsupported and oversized images', () => {
    expect(allowedDatasetImage({ name: 'a', path: 'train/a.PNG', size_bytes: 12 })).toBe(true)
    expect(allowedDatasetImage({ name: 'a', path: 'train/a.tif', size_bytes: 12 })).toBe(false)
    expect(allowedDatasetImage({ name: 'a', path: 'train/a.jpg', size_bytes: 5 * 1024 * 1024 + 1 })).toBe(false)
    expect(allowedDatasetImage({ name: 'a', path: 'train/a.jpg', size_bytes: 0 })).toBe(false)
  })
  it('uses distinct creation and replacement JSON routes', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, headers: { get: () => 'application/json' }, json: async () => ({ id: 'example' }) })
    vi.stubGlobal('fetch', fetchMock)
    const input = { release_id: 'release', image_path: 'train/a.png', shapes_json: [{ shape_type: 'box' as const, points: [0, 0, 1, 1] }], caption: '示例' }
    await api.createTaskClassExampleFromDataset('task', { ...input, class_key: 'scratch' })
    await api.updateTaskClassExampleFromDataset('task', 'example', input)
    expect(fetchMock.mock.calls.map(([url, init]) => [url, init.method])).toEqual([
      ['/api/tasks/task/class-examples/from-dataset', 'POST'],
      ['/api/tasks/task/class-examples/example/from-dataset', 'PATCH'],
    ])
  })
})
