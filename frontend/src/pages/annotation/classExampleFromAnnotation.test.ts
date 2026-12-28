import { afterEach, describe, expect, it, vi } from 'vitest'
import { api, type AnnotationImageApiResponse, type TaskClassExample } from '../../api'
import { canSaveAnnotationExample, confirmedShapesByClass, exampleCount, exampleDisabledReason, saveAnnotationExample, shapeIdsForClass } from './classExampleFromAnnotation'

const shape = (id: string, class_name: string, status: 'confirmed' | 'draft') => ({ id, class_name, status, class_id: 0, shape_type: 'box' as const, coordinates: [0.5, 0.5, 0.2, 0.2], source: 'manual' as const, created_at: '', updated_at: '' })
const image: AnnotationImageApiResponse = { frame_id: 'frame', task_id: 'task', task_type: 'detect', image_path: '', width: 10, height: 10, status: 'reviewed', revision: 1, classes: ['a', 'b'], shapes: [shape('a1', 'a', 'confirmed'), shape('a2', 'a', 'confirmed'), shape('b1', 'b', 'confirmed'), shape('draft', 'a', 'draft')], created_at: '', updated_at: '' }

describe('create class example from annotation', () => {
  afterEach(() => vi.unstubAllGlobals())
  it('requires review and at least one confirmed annotation', () => {
    expect(exampleDisabledReason({ ...image, status: 'pending' })).toBe('审核通过后可设为示例图')
    expect(exampleDisabledReason({ ...image, shapes: [shape('draft', 'a', 'draft')] })).toBe('暂无已确认标注')
    expect(exampleDisabledReason(image)).toBeUndefined()
  })
  it('groups confirmed shapes by class and defaults only that class to selected', () => {
    const groups = confirmedShapesByClass(image)
    expect(shapeIdsForClass(groups, 'a')).toEqual(['a1', 'a2'])
    expect(shapeIdsForClass(groups, 'b')).toEqual(['b1'])
    expect(shapeIdsForClass(groups, 'missing')).toEqual([])
  })
  it('requires a selected shape, caption and quota before saving', () => {
    const valid = { loading: false, loadFailed: false, classKey: 'a', shapeIds: ['a1'], caption: '说明', count: 2 }
    expect(canSaveAnnotationExample(valid)).toBe(true)
    expect(canSaveAnnotationExample({ ...valid, shapeIds: [] })).toBe(false)
    expect(canSaveAnnotationExample({ ...valid, caption: '  ' })).toBe(false)
    expect(canSaveAnnotationExample({ ...valid, count: 3 })).toBe(false)
    expect(exampleCount([{ class_key: 'a' }, { class_key: 'a' }, { class_key: 'b' }] as TaskClassExample[], 'a')).toBe(2)
  })
  it('posts the selected identifiers and caption to the annotation endpoint', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, headers: { get: () => 'application/json' }, json: async () => ({ id: 'example' }) })
    vi.stubGlobal('fetch', fetchMock)
    await api.createTaskClassExampleFromAnnotation('task', { frame_id: 'frame', class_key: 'b', shape_ids: ['b1'], caption: '说明' })
    expect(fetchMock).toHaveBeenCalledWith('/api/tasks/task/class-examples/from-annotation', expect.objectContaining({ method: 'POST', body: JSON.stringify({ frame_id: 'frame', class_key: 'b', shape_ids: ['b1'], caption: '说明' }) }))
  })
  it('refreshes the loaded examples on success and returns a visible error on failure', async () => {
    const example = { id: 'example' } as TaskClassExample
    const onSaved = vi.fn()
    expect(await saveAnnotationExample(async () => example, onSaved)).toBeUndefined()
    expect(onSaved).toHaveBeenCalledWith(example)
    expect(await saveAnnotationExample(async () => { throw new Error('图片超过 5 MB') }, onSaved)).toBe('图片超过 5 MB')
    expect(onSaved).toHaveBeenCalledTimes(1)
  })
})
