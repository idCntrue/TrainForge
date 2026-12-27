import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { api } from '../../api'
import { viewFromPath, navigationLabels } from '../../navigation'
import HardExamplesPage from './HardExamplesPage'
import { MiningButton } from './HardExampleActions'
import { hardExampleSourceId, hardExampleSourceSearch } from './hardExampleLinks'

describe('hard example workflow', () => {
  afterEach(() => vi.unstubAllGlobals())
  it('exposes the queue through navigation and renders its filters', () => {
    expect(viewFromPath('/hard-examples')).toBe('hard-examples')
    expect(navigationLabels['hard-examples']).toBe('难例回流')
    const html = renderToStaticMarkup(<HardExamplesPage onNavigate={vi.fn()} />)
    expect(html).toContain('难例回流')
    expect(html).toContain('搜索素材或备注')
  })
  it('posts mining and evaluation selection using the server contract', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, headers: { get: () => 'application/json' }, json: async () => ({ job_id: 'job', results: [], total: 0 }) })
    vi.stubGlobal('fetch', fetchMock)
    await api.mineHardExamples('run 1', { low: .15, high: .5, max_items: 50 })
    await api.hardExamplesFromEvaluation('eval', { image_relpaths: ['test/a.jpg'] })
    expect(fetchMock.mock.calls[0][0]).toBe('/api/inference-runs/run%201/low-confidence-mining')
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({ low: .15, high: .5, max_items: 50 })
    expect(JSON.parse(fetchMock.mock.calls[1][1].body)).toEqual({ image_relpaths: ['test/a.jpg'] })
  })
  it('renders an independent mining entry for a completed history record', () => {
    expect(renderToStaticMarkup(<MiningButton runId="completed-without-items" />)).toContain('挖掘低置信难例')
  })
  it('round trips source identifiers in navigation links', () => {
    for (const kind of ['inference', 'evaluation'] as const) {
      const search = hardExampleSourceSearch(kind, '记录 / 1')
      expect(hardExampleSourceId(kind, search)).toBe('记录 / 1')
    }
  })
})
