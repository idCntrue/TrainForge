import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import type { DatasetReleaseSummary } from '../../api'
import DatasetTreeTable from './DatasetTreeTable'

function release(name: string, version: string, createdAt: string): DatasetReleaseSummary {
  return {
    id: `${name}-${version}`,
    task_id: name,
    annotation_export_id: `export-${name}`,
    display_name: `${name} 数据集`,
    version,
    status: 'published',
    release_path: `dataset-releases/${name}/dataset-v${version}`,
    created_at: createdAt,
    requested_ratios: { train: 70, val: 20, test: 10 },
    actual_ratios: {},
    split_counts: { train: 7, val: 2, test: 1 },
    sample_count: 10,
    split_seed: 42,
    grouping_strategy: 'source-video',
  }
}

describe('DatasetTreeTable', () => {
  it('renders one row per dataset with versions collapsed by default', () => {
    const markup = renderToStaticMarkup(<DatasetTreeTable data={[
      release('floor-slab', '0.1.0', '2026-11-24T09:00:00'),
      release('floor-slab', '0.1.1', '2026-11-24T10:00:00'),
    ]} />)

    expect(markup).toContain('floor-slab 数据集')
    expect(markup).toContain('2 个版本')
    expect(markup).toContain('最新')
    // The version rows stay hidden until the dataset row is expanded.
    expect(markup).not.toContain('v0.1.1')
  })

  it('pages at 10 datasets', () => {
    const data = Array.from({ length: 12 }, (_, index) => release(`dataset-${index + 1}`, '1.0.0', `2026-11-${String(index + 1).padStart(2, '0')}T00:00:00`))
    const markup = renderToStaticMarkup(<DatasetTreeTable data={data} />)

    expect(markup).toContain('dataset-12 数据集')
    expect(markup).toContain('dataset-3 数据集')
    // Sorted newest first, so the two oldest datasets fall onto page two.
    expect(markup).not.toContain('dataset-1 数据集')
    expect(markup).not.toContain('dataset-2 数据集')
    expect(markup).toContain('ant-pagination')
  })
})
