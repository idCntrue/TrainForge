import { describe, expect, it } from 'vitest'

import type { TrainingRun } from '../../../platform/types'
import {
  cardActions,
  configSummary,
  createdLabel,
  datasetLabel,
  groupTrainingRuns,
  statusNote,
} from './trainingRunCardPresentation'

function run(overrides: Partial<TrainingRun> = {}): TrainingRun {
  return {
    id: 'run-1',
    name: 'otis-v020-y26m-640-qa',
    task: 'segment',
    status: 'completed',
    phase: 'training',
    progress: 100,
    epoch: 60,
    epochs: 60,
    datasetReleaseId: 'release-1',
    datasetName: 'dataset-20261118',
    baseModel: 'yolo26s-seg.pt',
    batch: 16,
    imageSize: 640,
    device: 'cuda:0',
    createdAt: '2026/11/18 12:20:33',
    duration: '04:00:00',
    metrics: { primaryLabel: 'Mask mAP50', primary: 0.861 },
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

describe('trainingRunCardPresentation', () => {
  it('groups runs into the three user-facing sections, preserving order', () => {
    const groups = groupTrainingRuns([
      run({ id: 'running', status: 'running' }),
      run({ id: 'done', status: 'completed' }),
      run({ id: 'failed', status: 'failed' }),
      run({ id: 'queued', status: 'queued' }),
    ])
    expect(groups.map((group) => group.key)).toEqual(['active', 'done', 'problem'])
    expect(groups.map((group) => group.runs.map((item) => item.id))).toEqual([
      ['running', 'queued'],
      ['done'],
      ['failed'],
    ])
  })

  it('avoids repeating the version when the release display name already contains it', () => {
    const releases = [{ id: 'release-1', task_id: 'OTIS', version: '0.1.7', display_name: 'OTIS 外観巡検 0.1.7' }]
    expect(datasetLabel(run(), releases)).toBe('OTIS 外観巡検 0.1.7')
    expect(datasetLabel(run(), [{ ...releases[0], display_name: 'OTIS 外観巡検' }])).toBe('OTIS 外観巡検 · v0.1.7')
    expect(datasetLabel(run(), [])).toBe('dataset-20261118')
  })

  it('summarizes the configuration without duplicating the device line', () => {
    expect(configSummary(run())).toBe('yolo26s-seg.pt · 640px · batch 16 · GPU')
    expect(configSummary(run({ baseModel: '', device: 'cpu' }))).toBe('自定义权重 · 640px · batch 16 · CPU')
    expect(configSummary(run({
      executionMode: 'resume',
      baseModel: 'C:\\runs\\training-parent\\ultralytics\\weights\\last.pt',
    }))).toBe('断点续训 · 640px · batch 16 · GPU')
  })

  it('shortens timestamps and explains where a run stopped', () => {
    expect(createdLabel('2026/11/18 12:20:33')).toBe('11-18 12:20')
    expect(createdLabel('')).toBe('时间未知')
    expect(statusNote(run({ status: 'failed', epoch: 7, epochs: 60 }))).toBe('用时 04:00:00')
    expect(statusNote(run({ status: 'queued' }))).toBe('轮到后自动开始')
    expect(statusNote(run({ status: 'completed' }))).toBe('用时 04:00:00')
  })

  it('offers only the actions that make sense for the status', () => {
    expect(cardActions(run({ status: 'running' }))).toEqual(['stop', 'details'])
    expect(cardActions(run({ status: 'completed' }))).toEqual(['register', 'details'])
    expect(cardActions(run({ status: 'failed' }))).toEqual(['diagnose'])
    expect(cardActions(run({ status: 'interrupted' }))).toEqual(['details'])
  })

  it('leads with resume only when the backend found a surviving checkpoint', () => {
    expect(cardActions(run({ status: 'failed', canResume: true }))).toEqual(['resume', 'diagnose'])
    expect(cardActions(run({ status: 'interrupted', canResume: true }))).toEqual(['resume', 'details'])
    // A cancelled run is a deliberate stop, never offered for resume.
    expect(cardActions(run({ status: 'cancelled', canResume: true }))).toEqual(['details'])
    expect(cardActions(run({ status: 'completed', canResume: true }))).toEqual(['register', 'details'])
  })
})
