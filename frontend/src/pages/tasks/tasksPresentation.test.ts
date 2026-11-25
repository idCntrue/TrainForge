import { describe, expect, it } from 'vitest'

import type { TaskOverview, TaskUsage } from '../../api'
import {
  buildClassPayload,
  classContractRows,
  classContractText,
  deleteImpactText,
  filterTasks,
  formatRelativeTime,
  sortTasks,
  taskAnnotationProgress,
  taskNextStep,
  taskTotals,
  validateClassDraft,
} from './tasksPresentation'

const usage = (overrides: Partial<TaskUsage> = {}): TaskUsage => ({
  image_total: 0,
  image_pending: 0,
  image_annotated: 0,
  image_reviewed: 0,
  class_shape_counts: {},
  collections: 0,
  video_assets: 0,
  video_bytes: 0,
  dataset_releases: 0,
  latest_release_at: null,
  recent_releases: [],
  training_runs: 0,
  active_training_runs: 0,
  latest_training_at: null,
  models: 0,
  published_models: 0,
  latest_model_at: null,
  inference_runs: 0,
  latest_inference_at: null,
  last_activity_at: null,
  ...overrides,
})

const task = (id: string, overrides: {
  display_name?: string | null
  task_type?: 'detect' | 'segment'
  classes?: string[]
  displayNames?: Record<string, string>
  usage?: Partial<TaskUsage>
} = {}): TaskOverview => ({
  id,
  display_name: overrides.display_name ?? null,
  task_type: overrides.task_type ?? 'detect',
  annotation_format: overrides.task_type === 'segment' ? 'yolo-seg' : 'yolo-detect',
  classes: overrides.classes ?? ['scratch'],
  class_display_names: overrides.displayNames ?? {},
  created_at: '2026-01-01T00:00:00Z',
  usage: usage(overrides.usage),
})

describe('taskAnnotationProgress', () => {
  it('counts annotated and reviewed images as done', () => {
    const progress = taskAnnotationProgress(usage({ image_total: 40, image_annotated: 10, image_reviewed: 20, image_pending: 10 }))
    expect(progress).toEqual({ total: 40, done: 30, pending: 10, reviewed: 20, percent: 75 })
  })

  it('reports zero percent without images', () => {
    expect(taskAnnotationProgress(usage()).percent).toBe(0)
  })

  it('never exceeds the total when statuses overlap in bad data', () => {
    const progress = taskAnnotationProgress(usage({ image_total: 5, image_annotated: 4, image_reviewed: 4 }))
    expect(progress.done).toBe(5)
    expect(progress.percent).toBe(100)
  })
})

describe('taskTotals', () => {
  it('sums the console header metrics', () => {
    const totals = taskTotals([
      task('a', { usage: { image_total: 10, image_reviewed: 3, dataset_releases: 2, published_models: 1, active_training_runs: 1 } }),
      task('b', { usage: { image_total: 5, image_reviewed: 5, dataset_releases: 1, published_models: 2 } }),
    ])
    expect(totals).toEqual({ tasks: 2, images: 15, reviewed: 8, releases: 3, publishedModels: 3, activeTraining: 1 })
  })
})

describe('filterTasks and sortTasks', () => {
  const tasks = [
    task('signs', { display_name: '电梯标识', classes: ['plate'], displayNames: { plate: '铭牌' }, usage: { image_total: 30, published_models: 0, last_activity_at: '2026-03-01T00:00:00Z' } }),
    task('defects', { display_name: '表面缺陷', classes: ['scratch', 'dent'], usage: { image_total: 10, published_models: 2, last_activity_at: '2026-03-03T00:00:00Z' } }),
    task('seg-task', { task_type: 'segment', classes: ['crack'], usage: { image_total: 20, published_models: 1, last_activity_at: '2026-03-02T00:00:00Z' } }),
  ]

  it('matches names, ids, class identifiers and Chinese class names', () => {
    expect(filterTasks(tasks, { query: '缺陷' }).map((item) => item.id)).toEqual(['defects'])
    expect(filterTasks(tasks, { query: 'SEG-' }).map((item) => item.id)).toEqual(['seg-task'])
    expect(filterTasks(tasks, { query: 'dent' }).map((item) => item.id)).toEqual(['defects'])
    expect(filterTasks(tasks, { query: '铭牌' }).map((item) => item.id)).toEqual(['signs'])
  })

  it('filters by task type', () => {
    expect(filterTasks(tasks, { taskType: 'segment' }).map((item) => item.id)).toEqual(['seg-task'])
    expect(filterTasks(tasks, { taskType: 'detect' }).map((item) => item.id)).toEqual(['signs', 'defects'])
  })

  it('sorts by activity, image count and model count', () => {
    expect(sortTasks(tasks, 'activity').map((item) => item.id)).toEqual(['defects', 'seg-task', 'signs'])
    expect(sortTasks(tasks, 'images').map((item) => item.id)).toEqual(['signs', 'seg-task', 'defects'])
    expect(sortTasks(tasks, 'models').map((item) => item.id)).toEqual(['defects', 'seg-task', 'signs'])
  })

  it('does not mutate the source list', () => {
    const source = [...tasks]
    sortTasks(tasks, 'images')
    expect(tasks).toEqual(source)
  })
})

describe('formatRelativeTime', () => {
  const now = new Date('2026-03-10T12:00:00Z').getTime()

  it('formats recent and older timestamps', () => {
    expect(formatRelativeTime('2026-03-10T11:59:40Z', now)).toBe('刚刚')
    expect(formatRelativeTime('2026-03-10T11:30:00Z', now)).toBe('30 分钟前')
    expect(formatRelativeTime('2026-03-10T09:00:00Z', now)).toBe('3 小时前')
    expect(formatRelativeTime('2026-03-08T12:00:00Z', now)).toBe('2 天前')
    expect(formatRelativeTime('2026-02-01T12:00:00Z', now)).toBe('2026-02-01')
  })

  it('handles missing and invalid values', () => {
    expect(formatRelativeTime(null, now)).toBe('—')
    expect(formatRelativeTime('not-a-date', now)).toBe('—')
  })
})

describe('classContractRows', () => {
  it('keeps class ids stable and joins instance counts', () => {
    const rows = classContractRows(task('defects', {
      classes: ['scratch', 'dent'],
      displayNames: { scratch: '划痕' },
      usage: { class_shape_counts: { dent: 7 } },
    }))
    expect(rows).toEqual([
      { classId: 0, className: 'scratch', displayName: '划痕', instances: 0 },
      { classId: 1, className: 'dent', displayName: '', instances: 7 },
    ])
  })
})

describe('classContractText', () => {
  it('keeps class ids in order and comments Chinese display names', () => {
    const text = classContractText(task('defects', {
      display_name: '表面缺陷',
      classes: ['scratch', 'dent'],
      displayNames: { scratch: '划痕' },
    }))
    expect(text).toBe([
      '# 表面缺陷 (defects) · yolo-detect · 2 类',
      'names:',
      '  0: scratch  # 划痕',
      '  1: dent',
    ].join('\n'))
  })
})

describe('validateClassDraft and buildClassPayload', () => {
  it('rejects empty, invalid and duplicate identifiers', () => {
    expect(validateClassDraft([])).toContain('至少')
    expect(validateClassDraft([{ name: '  ' }])).toContain('不能为空')
    expect(validateClassDraft([{ name: 'class name' }])).toContain('只能包含')
    expect(validateClassDraft([{ name: 'dent' }, { name: 'dent' }])).toContain('重复')
    expect(validateClassDraft([{ name: 'dent' }, { name: 'scratch' }])).toBeNull()
  })

  it('trims names and keeps only non-empty display names', () => {
    expect(buildClassPayload([
      { name: ' scratch ', display_name: ' 划痕 ' },
      { name: 'dent', display_name: '  ' },
    ])).toEqual({
      classes: ['scratch', 'dent'],
      classDisplayNames: { scratch: '划痕' },
    })
  })
})

describe('deleteImpactText', () => {
  it('lists downstream data, or says there is none', () => {
    expect(deleteImpactText(usage({ dataset_releases: 2, training_runs: 3, models: 1, inference_runs: 4, collections: 5, image_total: 60 })))
      .toBe('该任务下还有 2 个数据集版本、3 次训练、1 个模型版本、4 次推理、5 个视频批次、60 张标注图片。')
    expect(deleteImpactText(usage())).toContain('没有任何下游数据')
  })
})

describe('taskNextStep', () => {
  it('walks the pipeline from data import to inference', () => {
    expect(taskNextStep(task('a')).label).toBe('导入视频或图片')
    expect(taskNextStep(task('a', { usage: { collections: 2 } })).label).toBe('抽帧并挑选图片')
    expect(taskNextStep(task('a', { usage: { image_total: 10, image_pending: 4 } })).label).toBe('继续标注')
    expect(taskNextStep(task('a', { usage: { image_total: 10 } })).label).toBe('导出数据集版本')
    expect(taskNextStep(task('a', {
      usage: { image_total: 10, dataset_releases: 1, recent_releases: [{ id: 'release-1', version: '1.0.0', status: 'published', created_at: '2026-01-01T00:00:00Z' }] },
    })).label).toBe('用数据集训练')
    expect(taskNextStep(task('a', { usage: { image_total: 10, dataset_releases: 1, training_runs: 1 } })).label).toBe('发布一个模型')
    expect(taskNextStep(task('a', { usage: { image_total: 10, dataset_releases: 1, training_runs: 1, models: 1, published_models: 1 } })).label).toBe('运行一次推理')
  })

  it('links the annotation and training handoffs with a task or release id', () => {
    expect(taskNextStep(task('defects', { usage: { image_total: 10, image_pending: 2 } })).search).toBe('?task_id=defects&sync=1')
    const step = taskNextStep(task('defects', {
      usage: { image_total: 10, dataset_releases: 1, recent_releases: [{ id: 'release-9', version: '2.0.0', status: 'published', created_at: '2026-01-01T00:00:00Z' }] },
    }))
    expect(step.search).toBe('?dataset_release_id=release-9&create=1')
  })
})
