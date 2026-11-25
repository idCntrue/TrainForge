import { describe, expect, it } from 'vitest'
import type { DatasetReleaseSummary } from '../../api'
import { buildDatasetGroups, compareReleaseVersions, datasetGroupName, releaseImageCount } from './datasetTree'

function release(overrides: Partial<DatasetReleaseSummary> & Pick<DatasetReleaseSummary, 'id' | 'version'>): DatasetReleaseSummary {
  return {
    task_id: 'floor-slab',
    annotation_export_id: 'export-1',
    display_name: 'floor-slab 数据集',
    status: 'published',
    release_path: `dataset-releases/floor-slab/${overrides.id}`,
    created_at: '2026-11-24T00:00:00',
    requested_ratios: { train: 70, val: 20, test: 10 },
    actual_ratios: {},
    split_counts: { train: 10, val: 5, test: 5 },
    split_seed: 42,
    grouping_strategy: 'source-video',
    ...overrides,
  }
}

describe('datasetGroupName', () => {
  it('keeps a plain display name as-is', () => {
    expect(datasetGroupName(release({ id: 'r1', version: '0.1.1' }))).toBe('floor-slab 数据集')
  })

  it('strips a trailing version already embedded in the name', () => {
    const entry = release({ id: 'r1', version: '0.1.7', display_name: 'OTIS 外観巡検 0.1.7' })
    expect(datasetGroupName(entry)).toBe('OTIS 外観巡検')
  })

  it('strips a trailing v-prefixed version and separators', () => {
    const entry = release({ id: 'r1', version: '2.0.0', display_name: '面板检测 · v2.0.0' })
    expect(datasetGroupName(entry)).toBe('面板检测')
  })

  it('falls back to the task id when no display name is set', () => {
    const entry = release({ id: 'r1', version: '1.0.0', display_name: '' })
    expect(datasetGroupName(entry)).toBe('floor-slab')
  })

  it('does not strip a version-looking number that is not the full version', () => {
    const entry = release({ id: 'r1', version: '1.0.0', display_name: '产线 3.0 数据集' })
    expect(datasetGroupName(entry)).toBe('产线 3.0 数据集')
  })
})

describe('compareReleaseVersions', () => {
  it('sorts numerically, not lexically', () => {
    expect(compareReleaseVersions('0.1.10', '0.1.9')).toBeGreaterThan(0)
    expect(compareReleaseVersions('0.1.0', '0.1.1')).toBeLessThan(0)
    expect(compareReleaseVersions('v1.2.0', '1.2.0')).toBe(0)
  })
})

describe('releaseImageCount', () => {
  it('prefers sample_count from the manifest', () => {
    expect(releaseImageCount(release({ id: 'r1', version: '1.0.0', sample_count: 837 }))).toBe(837)
  })

  it('falls back to summing split counts', () => {
    expect(releaseImageCount(release({ id: 'r1', version: '1.0.0' }))).toBe(20)
  })

  it('returns null when neither is recorded', () => {
    expect(releaseImageCount(release({ id: 'r1', version: '1.0.0', split_counts: {} }))).toBeNull()
  })
})

describe('buildDatasetGroups', () => {
  it('groups versions under one dataset and sorts them newest first', () => {
    const groups = buildDatasetGroups([
      release({ id: 'floor-0.1.0', version: '0.1.0', created_at: '2026-11-24T09:31:00' }),
      release({ id: 'floor-0.1.1', version: '0.1.1', created_at: '2026-11-24T10:15:00' }),
      release({ id: 'stair-0.1.0', version: '0.1.0', display_name: 'stair-tread 数据集', task_id: 'stair-tread', created_at: '2026-11-24T09:29:00' }),
    ])

    expect(groups).toHaveLength(2)
    expect(groups[0].name).toBe('floor-slab 数据集')
    expect(groups[0].versionCount).toBe(2)
    expect(groups[0].releases.map((item) => item.version)).toEqual(['0.1.1', '0.1.0'])
    expect(groups[0].latest.id).toBe('floor-0.1.1')
    expect(groups[0].lastPublishedAt).toBe('2026-11-24T10:15:00')
    expect(groups[1].name).toBe('stair-tread 数据集')
  })

  it('merges releases whose display names carry the version', () => {
    const groups = buildDatasetGroups([
      release({ id: 'otis-0.1.7', version: '0.1.7', display_name: 'OTIS 外観巡検 0.1.7' }),
      release({ id: 'otis-0.1.8', version: '0.1.8', display_name: 'OTIS 外観巡検 0.1.8' }),
    ])
    expect(groups).toHaveLength(1)
    expect(groups[0].versionCount).toBe(2)
    expect(groups[0].latest.version).toBe('0.1.8')
  })

  it('collects every task id behind a dataset and exposes the latest image count', () => {
    const groups = buildDatasetGroups([
      release({ id: 'r1', version: '1.0.0', task_id: 'task-a', split_counts: { train: 4 } }),
      release({ id: 'r2', version: '1.1.0', task_id: 'task-b', sample_count: 99 }),
    ])
    expect(groups[0].taskIds).toEqual(['task-a', 'task-b'])
    expect(groups[0].imageCount).toBe(99)
  })

  it('returns no groups for an empty list', () => {
    expect(buildDatasetGroups([])).toEqual([])
  })
})
