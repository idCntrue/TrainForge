import { describe, expect, it, vi } from 'vitest'

import { annotationHandoffSearch, createAnnotationHandoffSync, createReviewSaveLock, initialTrainingHandoffValues, parseAnnotationHandoff, parseTrainingHandoff, resolveReviewTaskId, reviewHandoffSearch, saveAndHandoff, trainingHandoffSearch, trainingHandoffValues } from './workflowHandoff'
import { parseReviewUrlState } from './pages/review/reviewUrlState'

describe('data workflow handoffs', () => {
  it('prefills safe CPU segmentation defaults before the form is mounted', () => {
    const result = initialTrainingHandoffValues('new', [{ id: 'new', task_id: 'signs', status: 'published' }], [{ id: 'signs', task_type: 'segment', classes: ['sign'] }])
    expect(result).toMatchObject({ datasetReleaseId: 'new', task: 'segment', selectedClasses: ['sign'], device: 'cpu', batch: 1, imageSize: 640, epochs: 150, presetId: 'cpu-balanced' })
  })

  it('preserves safe detection defaults and clones mutable initial values', () => {
    const releases = [{ id: 'new', task_id: 'signs', status: 'published' }]
    const tasks = [{ id: 'signs', task_type: 'detect' as const, classes: ['sign'] }]
    const first = initialTrainingHandoffValues('new', releases, tasks)
    expect(first).toMatchObject({ task: 'detect', device: 'cpu', batch: 2, imageSize: 640, epochs: 150 })
    first.selectedClasses?.push('changed')
    if (first.augmentation) first.augmentation.mosaic = 0
    const second = initialTrainingHandoffValues('new', releases, tasks)
    expect(second.selectedClasses).toEqual(['sign'])
    expect(second.augmentation?.mosaic).toBe(0.5)
  })

  it('locks synchronously and shares pending saves until completion', async () => {
    let finish!: () => void
    const pending = new Promise<void>((resolve) => { finish = resolve })
    const save = vi.fn(() => pending)
    const lock = createReviewSaveLock()
    expect(lock.isSaving()).toBe(false)
    const first = lock.run(save)
    expect(lock.isSaving()).toBe(true)
    expect(lock.run(save)).toBe(first)
    expect(save).toHaveBeenCalledTimes(1)
    finish()
    await first
    expect(lock.isSaving()).toBe(false)
    await lock.run(async () => undefined)
    expect(lock.isSaving()).toBe(false)
  })

  it('unlocks after a failed save and permits retry without swallowing failure', async () => {
    const lock = createReviewSaveLock()
    const save = vi.fn().mockRejectedValueOnce(new Error('save failed')).mockResolvedValue(undefined)
    await expect(lock.run(save)).rejects.toThrow('save failed')
    expect(lock.isSaving()).toBe(false)
    await expect(lock.run(save)).resolves.toBeUndefined()
    expect(save).toHaveBeenCalledTimes(2)
  })

  it('unlocks if a save throws before returning a promise', async () => {
    const lock = createReviewSaveLock()
    await expect(lock.run(() => { throw new Error('synchronous failure') })).rejects.toThrow('synchronous failure')
    expect(lock.isSaving()).toBe(false)
    await expect(lock.run(async () => undefined)).resolves.toBeUndefined()
  })
  it('opens the uploaded batch without hiding already-selected uploads', () => {
    expect(parseReviewUrlState(reviewHandoffSearch('batch 甲&乙'))).toEqual({ batch: 'batch 甲&乙', status: 'all', page: 1, search: '' })
  })

  it('resolves the business task from the batch collection, not the first task', () => {
    expect(resolveReviewTaskId('batch-2', [{ id: 'batch-2', collection_id: 'collection-2' }], [{ id: 'collection-1', task_id: 'wrong' }, { id: 'collection-2', task_id: 'inspection' }])).toBe('inspection')
    expect(resolveReviewTaskId('missing', [], [])).toBeUndefined()
  })

  it('preserves task identity and requests pending annotation sync explicitly', () => {
    expect(parseAnnotationHandoff(annotationHandoffSearch('task 甲&乙'))).toEqual({ taskId: 'task 甲&乙', autoSync: true })
    expect(parseAnnotationHandoff('')).toEqual({ taskId: undefined, autoSync: false })
    expect(parseAnnotationHandoff('?sync=1')).toEqual({ taskId: undefined, autoSync: false })
  })

  it('navigates only after the save succeeds', async () => {
    const events: string[] = []
    await saveAndHandoff(async () => { events.push('save') }, () => { events.push('navigate') })
    expect(events).toEqual(['save', 'navigate'])
    const navigate = vi.fn()
    await expect(saveAndHandoff(async () => { throw new Error('save failed') }, navigate)).rejects.toThrow('save failed')
    expect(navigate).not.toHaveBeenCalled()
  })

  it('opens creation only for the explicitly handed-off release', () => {
    expect(parseTrainingHandoff(trainingHandoffSearch('release 甲&乙'))).toBe('release 甲&乙')
    expect(parseTrainingHandoff('?dataset_release_id=old')).toBeUndefined()
    expect(parseTrainingHandoff('')).toBeUndefined()
  })

  it('shares automatic sync between effect replays instead of duplicating requests', async () => {
    const sync = vi.fn().mockResolvedValue({ synced_count: 3, total_count: 12 })
    const synchronize = createAnnotationHandoffSync('inspection', sync)
    const first = synchronize()
    const second = synchronize()
    expect(second).toBe(first)
    await expect(first).resolves.toEqual({ synced_count: 3, total_count: 12 })
    await synchronize()
    expect(sync).toHaveBeenCalledTimes(1)
    expect(sync).toHaveBeenCalledWith('inspection')
  })

  it('allows explicit retry when sync fails', async () => {
    const sync = vi.fn().mockRejectedValueOnce(new Error('sync failed')).mockResolvedValue({ synced_count: 1, total_count: 1 })
    const synchronize = createAnnotationHandoffSync('inspection', sync)
    await expect(synchronize()).rejects.toThrow('sync failed')
    await expect(synchronize()).resolves.toEqual({ synced_count: 1, total_count: 1 })
    expect(sync).toHaveBeenCalledTimes(2)
  })

  it('prefills the released dataset and its own task and classes without starting training', () => {
    const releases = [{ id: 'new', task_id: 'signs', status: 'published' }, { id: 'failed', task_id: 'signs', status: 'dvc_failed' }]
    const tasks = [{ id: 'other', task_type: 'detect' as const, classes: ['wrong'] }, { id: 'signs', task_type: 'segment' as const, classes: ['door', 'sign'] }]
    expect(trainingHandoffValues('new', releases, tasks)).toEqual({ datasetReleaseId: 'new', task: 'segment', selectedClasses: ['door', 'sign'], classAliases: {} })
    expect(() => trainingHandoffValues('failed', releases, tasks)).toThrow('已发布')
    expect(() => trainingHandoffValues('missing', releases, tasks)).toThrow('已发布')
    expect(() => trainingHandoffValues('new', releases, [])).toThrow('任务')
  })
})
