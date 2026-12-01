import { describe, expect, it } from 'vitest'

import type { TrainingRunWatchItemApiResponse } from '../../../api'
import {
  loadNotifiedTrainingRuns,
  saveNotifiedTrainingRun,
  trainingRunMetricText,
  trainingRunNotificationText,
  trainingRunWatchEvents,
  updateTrainingRunStatuses,
} from './trainingRunWatch'

const item = (
  id: string,
  status: TrainingRunWatchItemApiResponse['status'],
  overrides: Partial<TrainingRunWatchItemApiResponse> = {},
): TrainingRunWatchItemApiResponse => ({
  id,
  name: `run ${id}`,
  task_type: 'detect',
  status,
  progress: 0,
  message: '',
  finished_at: null,
  updated_at: '2026-12-01T06:00:00Z',
  epoch: null,
  total_epochs: null,
  metrics: {},
  ...overrides,
})

const seen = (entries: Array<[string, string]>) => new Map(entries)

describe('trainingRunWatchEvents', () => {
  it('stays silent on the first poll so old completions are not replayed', () => {
    const events = trainingRunWatchEvents(new Map(), [
      item('done', 'completed', { finished_at: '2026-12-01T05:59:00Z' }),
      item('live', 'running'),
    ], null)
    expect(events).toEqual([])
  })

  it('reports a run that went from active to finished', () => {
    const events = trainingRunWatchEvents(seen([['run', 'running']]), [item('run', 'completed')], 1)
    expect(events.map((event) => [event.item.id, event.previousStatus])).toEqual([['run', 'running']])
  })

  it('reports a short run that started and finished between two polls', () => {
    const lastPollAt = Date.parse('2026-12-01T06:00:00Z')
    const events = trainingRunWatchEvents(new Map(), [
      item('smoke', 'completed', { finished_at: '2026-12-01T06:00:20Z' }),
    ], lastPollAt)
    expect(events.map((event) => event.item.id)).toEqual(['smoke'])
  })

  it('ignores completions older than the previous poll', () => {
    const lastPollAt = Date.parse('2026-12-01T06:00:00Z')
    const events = trainingRunWatchEvents(new Map(), [
      item('old', 'failed', { finished_at: '2026-12-01T05:59:00Z' }),
    ], lastPollAt)
    expect(events).toEqual([])
  })

  it('does not fire twice for an already finished run', () => {
    const events = trainingRunWatchEvents(
      seen([['run', 'completed']]),
      [item('run', 'completed', { finished_at: '2026-12-01T06:00:20Z' })],
      1,
    )
    expect(events).toEqual([])
  })
})

describe('updateTrainingRunStatuses', () => {
  it('replaces the remembered state instead of growing forever', () => {
    const previous = new Map([['gone', 'running']])
    updateTrainingRunStatuses(previous, [item('kept', 'evaluating')])
    expect([...previous.entries()]).toEqual([['kept', 'evaluating']])
  })
})

describe('trainingRunNotificationText', () => {
  it('summarises a completed run with its primary metric', () => {
    expect(trainingRunNotificationText(item('run', 'completed', {
      epoch: 50,
      total_epochs: 50,
      metrics: { map50_box: 0.9671 },
    }))).toEqual({ title: '训练完成：run run', body: '第 50/50 轮完成 · mAP50 0.967' })
  })

  it('uses the mask metric for segmentation runs', () => {
    expect(trainingRunMetricText(item('seg', 'completed', {
      task_type: 'segment',
      metrics: { map50_mask: 0.9, map50_box: 0.95 },
    }))).toBe('mAP50 0.900')
  })

  it('keeps the failure message when a run fails', () => {
    expect(trainingRunNotificationText(item('bad', 'failed', { message: 'CUDA out of memory' })))
      .toEqual({ title: '训练失败：run bad', body: 'CUDA out of memory' })
  })
})

describe('notified-run storage', () => {
  const memoryStorage = () => {
    const data = new Map<string, string>()
    return {
      getItem: (key: string) => data.get(key) ?? null,
      setItem: (key: string, value: string) => { data.set(key, value) },
    } as unknown as Storage
  }

  it('remembers announced runs across tabs', () => {
    const storage = memoryStorage()
    const now = Date.now()
    saveNotifiedTrainingRun(storage, 'run-1', now)
    expect(loadNotifiedTrainingRuns(storage, now).has('run-1')).toBe(true)
    expect(loadNotifiedTrainingRuns(storage, now).has('run-2')).toBe(false)
  })

  it('drops entries older than a week', () => {
    const storage = memoryStorage()
    const week = 7 * 24 * 60 * 60 * 1000
    saveNotifiedTrainingRun(storage, 'old', Date.now() - week - 1)
    expect(loadNotifiedTrainingRuns(storage, Date.now()).size).toBe(0)
  })
})
