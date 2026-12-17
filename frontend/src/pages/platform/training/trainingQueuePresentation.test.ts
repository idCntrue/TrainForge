import { describe, expect, it } from 'vitest'

import type { TrainingRun, TrainingStatus } from '../../../platform/types'
import {
  countTrainingRuns,
  filterTrainingRuns,
  groupVisibleTrainingRuns,
  progressSummary,
  sortTrainingRuns,
  summarizeTrainingRuns,
  trainingStatusGroup,
} from './trainingQueuePresentation'

function run(id: string, status: TrainingStatus, overrides: Partial<TrainingRun> = {}): TrainingRun {
  return {
    id,
    name: id,
    task: 'segment',
    status,
    phase: status,
    progress: 0,
    epoch: 0,
    epochs: 60,
    datasetReleaseId: 'release-1',
    datasetName: 'release-1',
    baseModel: 'yolo26s-seg.pt',
    batch: 16,
    imageSize: 640,
    device: 'cuda:0',
    createdAt: '2026/11/20 15:08:33',
    duration: '00:10:00',
    metrics: { primaryLabel: 'Mask mAP50' },
    logs: [],
    selectedClasses: [],
    classAliases: {},
    executionMode: 'train',
    presetId: 'custom',
    patience: 20,
    optimizer: 'auto',
    closeMosaic: 10,
    augmentProfile: 'standard',
    augmentation: {
      mosaic: 0.5, mixup: 0, copy_paste: 0, degrees: 5, translate: 0.1, scale: 0.3,
      fliplr: 0, hsv_h: 0.01, hsv_s: 0.5, hsv_v: 0.3,
    },
    ...overrides,
  }
}

describe('trainingQueuePresentation', () => {
  it('prioritizes active and problem runs while preserving every visible run and its group order', () => {
    const groups = groupVisibleTrainingRuns([run('done', 'completed'), run('failed', 'failed'), run('active', 'running'), run('interrupted', 'interrupted')])
    expect(groups.map(({ group, runs }) => [group, runs.map(({ id }) => id)])).toEqual([
      ['active', ['active']], ['problem', ['failed', 'interrupted']], ['done', ['done']],
    ])
    expect(groupVisibleTrainingRuns([])).toEqual([])
  })
  it('maps statuses into active, done and problem groups', () => {
    expect(trainingStatusGroup('running')).toBe('active')
    expect(trainingStatusGroup('queued')).toBe('active')
    expect(trainingStatusGroup('completed')).toBe('done')
    expect(trainingStatusGroup('failed')).toBe('problem')
    expect(trainingStatusGroup('cancelled')).toBe('problem')
    expect(trainingStatusGroup('interrupted')).toBe('problem')
  })

  it('lists running runs before queued, finished and failed ones', () => {
    const runs = [run('failed', 'failed'), run('done', 'completed'), run('queued', 'queued'), run('running', 'running')]
    expect(sortTrainingRuns(runs).map((item) => item.id)).toEqual(['running', 'queued', 'done', 'failed'])
  })

  it('filters by status group and task while keeping counts stable', () => {
    const runs = [
      run('a', 'running'),
      run('b', 'completed'),
      run('c', 'failed'),
      run('d', 'completed', { task: 'detect' }),
    ]
    expect(filterTrainingRuns(runs, { key: 'done' }).map((item) => item.id)).toEqual(['b', 'd'])
    expect(filterTrainingRuns(runs, { key: 'done', task: 'detect' }).map((item) => item.id)).toEqual(['d'])
    expect(countTrainingRuns(runs)).toEqual({ all: 4, active: 1, done: 2, problem: 1 })
    expect(countTrainingRuns(runs, 'segment')).toEqual({ all: 3, active: 1, done: 1, problem: 1 })
  })

  it('summarizes the queue and reports the best finished model', () => {
    const runs = [
      run('running', 'running'),
      run('queued', 'queued'),
      run('best', 'completed', { metrics: { primaryLabel: 'Mask mAP50', primary: 0.861 } }),
      run('older', 'completed', { metrics: { primaryLabel: 'Mask mAP50', primary: 0.834 } }),
      run('failed', 'failed'),
    ]
    const summary = summarizeTrainingRuns(runs)
    expect(summary).toMatchObject({ training: 1, queued: 1, completed: 2, problem: 1 })
    expect(summary.bestCompleted).toEqual({ name: 'best', label: 'Mask mAP50', value: 0.861 })
  })

  it('describes where a run stopped', () => {
    expect(progressSummary(run('q', 'queued'))).toBe('等待开始 · 60 轮')
    expect(progressSummary(run('r', 'running', { epoch: 21 }))).toBe('第 21/60 轮')
    expect(progressSummary(run('c', 'completed', { epoch: 60, progress: 100 }))).toBe('第 60/60 轮 已完成')
    expect(progressSummary(run('c2', 'completed', { epoch: 61, progress: 100 }))).toBe('第 60/60 轮 已完成')
    expect(progressSummary(run('f', 'failed', { epoch: 7 }))).toBe('停在第 7/60 轮')
  })
})
