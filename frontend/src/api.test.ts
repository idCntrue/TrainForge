import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ApiError, ImageImportBatchError, api, imageImportFailures } from './api'

describe('cascade delete requests', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('sends explicit cascade and artifact flags', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true })
    vi.stubGlobal('fetch', fetchMock)

    await api.deleteTrainingRun('training-1', true, true)
    await api.deleteModel('model-1', false, true)
    await api.deleteVideoCollection('collection-1', true, true)
    await api.deleteDatasetRelease('release-1', false, true)

    expect(fetchMock.mock.calls.map(([url]) => url)).toEqual([
      '/api/training-runs/training-1?delete_artifacts=true&cascade=true',
      '/api/model-versions/model-1?delete_artifacts=false&cascade=true',
      '/api/video-collections/collection-1?delete_artifacts=true&cascade=true',
      '/api/dataset-releases/release-1?delete_artifacts=false&cascade=true',
    ])
  })

  it('surfaces FastAPI detail instead of raw JSON', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: false,
      status: 409,
      text: () => Promise.resolve('{"detail":"delete dependent batches first"}'),
    }))

    await expect(api.deleteVideoCollection('collection-1', false, false)).rejects.toThrow(
      'delete dependent batches first',
    )
  })
})

describe('cancelling running operations', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('addresses the gate status, gate cancel and prelabel cancel routes', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce({
        ok: true,
        headers: { get: () => 'application/json' },
        json: () => Promise.resolve({ model_id: 'model-1', running: true }),
      })
      .mockResolvedValueOnce({
        ok: true,
        headers: { get: () => 'application/json' },
        json: () => Promise.resolve({ model_id: 'model-1', status: 'cancellation_requested' }),
      })
      .mockResolvedValueOnce({ ok: true })
    vi.stubGlobal('fetch', fetchMock)

    const status = await api.getModelGateStatus('model-1')
    await api.cancelModelGates('model-1')
    await api.cancelPrelabelRun('prelabel-abc')

    expect(status.running).toBe(true)
    expect(fetchMock.mock.calls.map(([url, init]) => [url, init?.method ?? 'GET'])).toEqual([
      ['/api/model-versions/model-1/gates/status', 'GET'],
      ['/api/model-versions/model-1/gates/cancel', 'POST'],
      ['/api/prelabel-runs/prelabel-abc/cancel', 'POST'],
    ])
  })
})

describe('training recovery actions', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('posts the resume request id to the resume route', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      headers: { get: () => 'application/json' },
      json: () => Promise.resolve({ id: 'training-child', execution_mode: 'resume' }),
    })
    vi.stubGlobal('fetch', fetchMock)

    const child = await api.resumeTrainingRun('training-parent', { request_id: 'req-1' })

    expect(child.id).toBe('training-child')
    expect(fetchMock.mock.calls.map(([url, init]) => [url, init?.method ?? 'GET', init?.body])).toEqual([
      ['/api/training-runs/training-parent/resume', 'POST', JSON.stringify({ request_id: 'req-1' })],
    ])
  })
})

describe('training run pagination', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('requests one page with the task scope encoded', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      headers: { get: () => 'application/json' },
      json: () => Promise.resolve({ items: [], total: 0, limit: 20, offset: 20, counts: {}, latest_completed: null }),
    })
    vi.stubGlobal('fetch', fetchMock)

    await api.listTrainingRunPage({ group: 'done', taskType: 'segment', limit: 20, offset: 20 })

    expect(fetchMock.mock.calls[0][0]).toBe(
      '/api/training-runs/page?group=done&limit=20&offset=20&task_type=segment',
    )
  })
})

describe('task requests', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('creates a task through the same-origin API', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: () => Promise.resolve({ id: 'defects' }),
    })
    vi.stubGlobal('fetch', fetchMock)

    await api.createTask({ id: 'defects', task_type: 'detect', classes: ['scratch'] })

    expect(fetchMock).toHaveBeenCalledWith('/api/tasks', expect.objectContaining({
      method: 'POST',
      body: JSON.stringify({ id: 'defects', task_type: 'detect', classes: ['scratch'] }),
    }))
  })

  it('shows the FastAPI detail when task creation is rejected', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: false,
      status: 409,
      text: () => Promise.resolve('{"detail":"task id already exists"}'),
    }))

    await expect(api.createTask({ id: 'defects', task_type: 'detect', classes: ['scratch'] })).rejects.toEqual(new Error('task id already exists'))
  })

  it('submits task type changes and preserves the 409 reason', async () => {
    const fetchMock = vi.fn().mockResolvedValueOnce({ ok: true, json: async () => ({ id: 'defects', task_type: 'segment' }) })
      .mockResolvedValueOnce({ ok: false, status: 409, text: async () => JSON.stringify({ detail: '该任务已有标注形状，不能直接切换任务类型' }) })
    vi.stubGlobal('fetch', fetchMock)
    const payload = { display_name: '', class_display_names: {}, append_classes: [], task_type: 'segment' as const }
    await expect(api.updateTask('defects', payload)).resolves.toMatchObject({ task_type: 'segment' })
    expect(fetchMock.mock.calls[0][1]).toMatchObject({ method: 'PATCH', body: JSON.stringify(payload) })
    await expect(api.updateTask('defects', payload)).rejects.toThrow('已有标注形状')
  })
})

describe('API validation errors', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('formats FastAPI validation details instead of rendering object placeholders', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: false,
      status: 422,
      text: () => Promise.resolve(JSON.stringify({
        detail: [
          { loc: ['body', 'epochs'], msg: 'Field required', type: 'missing' },
          { loc: ['body', 'batch'], msg: 'Field required', type: 'missing' },
        ],
      })),
    }))

    await expect(api.createTrainingRun({
      name: 'test',
      task_type: 'segment',
      dataset_release_id: 'dataset-1',
      base_model: 'yolo26s-seg.pt',
      device: 'cpu',
      selected_classes: ['sign'],
      class_aliases: {},
      preset_id: 'cpu-balanced',
    } as never)).rejects.toThrow('epochs：Field required；batch：Field required')
  })

  it('preserves structured training storage details', async () => {
    const detail = {
      code: 'insufficient_training_storage',
      message: '训练至少需要 10 GiB 可用空间',
      free_gib: 7.3,
      free_percent: 18.8,
      required_gib: 10,
      required_percent: 10,
      failed_checks: ['absolute'],
    }
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: false,
      status: 409,
      text: () => Promise.resolve(JSON.stringify({ detail })),
    }))

    const failure = await api.createTrainingRun({} as never).catch((error) => error)

    expect(failure).toBeInstanceOf(ApiError)
    expect(failure.message).toBe(detail.message)
    expect(failure.status).toBe(409)
    expect(failure.detail).toEqual(detail)
  })
})

describe('artifact URLs', () => {
  it('uses the same-origin API for annotation package downloads', () => {
    expect(api.getAnnotationPackageUrl('batch-1')).toBe('/api/annotation-packages/batch-1/download')
  })
})

describe('dataset release requests', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('sends the user-readable dataset name independently from the version', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      headers: { get: () => 'application/json' },
      json: () => Promise.resolve({ release_id: 'release-1', release_path: 'dataset-releases/release-1' }),
    })
    vi.stubGlobal('fetch', fetchMock)

    await api.releaseDataset(
      'inspection',
      'annotation-1',
      '巡检数据集',
      '1.2.0',
      { train: 70, val: 20, test: 10 },
      42,
    )

    expect(fetchMock).toHaveBeenCalledWith('/api/dataset-releases', expect.objectContaining({
      method: 'POST',
      body: JSON.stringify({
        task_id: 'inspection',
        annotation_import_id: 'annotation-1',
        display_name: '巡检数据集',
        version: '1.2.0',
        split_ratios: { train: 70, val: 20, test: 10 },
        split_seed: 42,
        split_mode: 'baseline',
        base_release_id: null,
      }),
    }))
  })

  it('sends incremental train-only release provenance', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      headers: { get: () => 'application/json' },
      json: () => Promise.resolve({ release_id: 'release-2', release_path: 'dataset-releases/release-2' }),
    })
    vi.stubGlobal('fetch', fetchMock)

    await api.releaseDataset(
      'inspection',
      'annotation-2',
      '巡检数据集增量版',
      '1.2.1',
      { train: 70, val: 20, test: 10 },
      42,
      'incremental_train_only',
      'dataset-inspection-1.2.0',
    )

    const [, options] = fetchMock.mock.calls[0]
    expect(JSON.parse(options.body)).toEqual(expect.objectContaining({
      split_mode: 'incremental_train_only',
      base_release_id: 'dataset-inspection-1.2.0',
    }))
  })
})

describe('annotation queue requests', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('serializes server pagination and status filters', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      headers: { get: () => 'application/json' },
      json: () => Promise.resolve({ items: [], page: 3, page_size: 30, total: 0, status_counts: {} }),
    })
    vi.stubGlobal('fetch', fetchMock)

    await api.listAnnotationImages('inspection', 'reviewed', 3, 30)

    expect(fetchMock).toHaveBeenCalledWith(
      '/api/annotation-images?task_id=inspection&status=reviewed&page=3&page_size=30',
      { credentials: 'same-origin' },
    )
    expect(api.getAnnotationThumbnailUrl('frame/1')).toBe('/api/annotation-images/frame%2F1/thumbnail')
  })

  it('requests the read-only quality report for a task', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      headers: { get: () => 'application/json' },
      json: () => Promise.resolve({ task_id: 'inspection', scanned_images: 0, scanned_shapes: 0, images_with_issues: 0, error_count: 0, warning_count: 0, code_counts: {}, issues: [], truncated: false }),
    })
    vi.stubGlobal('fetch', fetchMock)

    await api.getAnnotationQuality('inspection')

    expect(fetchMock).toHaveBeenCalledWith('/api/annotation-quality?task_id=inspection', { credentials: 'same-origin' })
  })
})

describe('frame recycle requests', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('appends browser images to an existing batch as multipart data', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      headers: { get: () => 'application/json' },
      json: () => Promise.resolve({ batch_id: 'batch-1', imported_count: 1, skipped_count: 0 }),
    })
    vi.stubGlobal('fetch', fetchMock)
    const file = new File(['image'], 'new.jpg', { type: 'image/jpeg' })

    await api.appendBatchImages('batch-1', [file])

    const [url, options] = fetchMock.mock.calls[0]
    expect(url).toBe('/api/frame-batches/batch-1/images')
    expect(options.method).toBe('POST')
    expect(options.body).toBeInstanceOf(FormData)
    expect(options.body.getAll('files')).toEqual([file])
  })

  it('uploads hundreds of appended images in sequential bounded requests', async () => {
    let activeRequests = 0
    let maxActiveRequests = 0
    const fetchMock = vi.fn().mockImplementation(async (_url: string, options: { body: FormData }) => {
      activeRequests += 1
      maxActiveRequests = Math.max(maxActiveRequests, activeRequests)
      const count = options.body.getAll('files').length
      await Promise.resolve()
      activeRequests -= 1
      return {
        ok: true,
        headers: { get: () => 'application/json' },
        json: () => Promise.resolve({ batch_id: 'batch-1', imported_count: count, frames: [] }),
      }
    })
    vi.stubGlobal('fetch', fetchMock)
    const files = Array.from(
      { length: 501 },
      (_, index) => new File(['image'], `image-${index}.jpg`, { type: 'image/jpeg' }),
    )
    const onProgress = vi.fn()

    const result = await api.appendBatchImages('batch-1', files, onProgress)

    expect(fetchMock).toHaveBeenCalledTimes(11)
    expect(fetchMock.mock.calls.map(([, options]) => (options.body as FormData).getAll('files').length)).toEqual([
      50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 1,
    ])
    expect(maxActiveRequests).toBe(1)
    expect(result.imported_count).toBe(501)
    expect(onProgress).toHaveBeenLastCalledWith(501, 501)
  })

  it('continues after a fully rejected batch and retains per-file failures', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce({ ok: false, status: 422, clone: () => ({ json: async () => ({}) }), text: async () => JSON.stringify({ detail: { code: 'image_validation_failed', message: '所有图片校验失败', failures: [{ filename: 'bad.jpg', reason: '图片损坏' }] } }) })
      .mockResolvedValueOnce({ ok: true, headers: { get: () => 'application/json' }, json: async () => ({ batch_id: 'batch-1', imported_count: 1, frames: [], failures: [{ filename: 'bad2.jpg', reason: '文件为空' }] }) })
    vi.stubGlobal('fetch', fetchMock)
    const files = Array.from({ length: 51 }, (_, index) => new File(['image'], `image-${index}.jpg`))
    const result = await api.appendBatchImages('batch-1', files)
    expect(result.imported_count).toBe(1)
    expect(result.failures).toEqual([{ filename: 'bad.jpg', reason: '图片损坏' }, { filename: 'bad2.jpg', reason: '文件为空' }])
    expect(fetchMock).toHaveBeenCalledTimes(2)
  })

  it('exposes all-invalid upload details and keeps prior failures after an interruption', async () => {
    const detail = { code: 'image_validation_failed', message: '所有图片校验失败', failures: [{ filename: 'bad.jpg', reason: '文件为空' }] }
    class RejectedUpload {
      upload = {}
      status = 422
      responseText = JSON.stringify({ detail })
      onload?: () => void
      open() {}
      send() { queueMicrotask(() => this.onload?.()) }
    }
    vi.stubGlobal('XMLHttpRequest', RejectedUpload)
    const rejected = () => ({ ok: false, status: 422, text: async () => JSON.stringify({ detail }) })
    const fetchMock = vi.fn().mockResolvedValueOnce({ ok: true, status: 200 }).mockResolvedValueOnce(rejected()).mockRejectedValueOnce(new Error('offline'))
    vi.stubGlobal('fetch', fetchMock)
    await expect(api.uploadImages('task', 'batch', [new File([], 'bad.jpg')])).rejects.toMatchObject({ status: 422, detail })
    expect(imageImportFailures(new ApiError(detail.message, 422, detail))).toEqual(detail.failures)
    const files = Array.from({ length: 51 }, (_, index) => new File(['image'], `image-${index}.jpg`))
    const error = await api.appendBatchImages('batch', files).catch((reason) => reason)
    expect(error).toBeInstanceOf(ImageImportBatchError)
    expect(error.failures).toEqual(detail.failures)
  })

  it('serializes cross-page trash filters and exclusions', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: () => Promise.resolve({ affected_count: 9, retention_days: 7 }) })
    vi.stubGlobal('fetch', fetchMock)

    await api.trashBatchFrames('batch-1', {
      mode: 'all_matching', status: 'selected', search: 'door', excluded_ids: ['frame-2'], request_id: 'request-1',
    })

    expect(fetchMock).toHaveBeenCalledWith('/api/frame-batches/batch-1/frames/trash', expect.objectContaining({
      method: 'POST',
      body: JSON.stringify({ mode: 'all_matching', status: 'selected', search: 'door', excluded_ids: ['frame-2'], request_id: 'request-1' }),
    }))
  })

  it('sends restore and confirmed permanent-delete requests', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: () => Promise.resolve({ affected_count: 2 }) })
    vi.stubGlobal('fetch', fetchMock)
    vi.stubGlobal('crypto', { randomUUID: () => 'request-2' })

    await api.restoreRecycledFrames(['frame-1', 'frame-2'])
    await api.purgeRecycledFrames(['frame-1', 'frame-2'])

    expect(fetchMock.mock.calls[0]).toEqual(['/api/recycle-bin/frames/restore', expect.objectContaining({
      method: 'POST', body: JSON.stringify({ ids: ['frame-1', 'frame-2'], request_id: 'request-2' }),
    })])
    expect(fetchMock.mock.calls[1]).toEqual(['/api/recycle-bin/frames', expect.objectContaining({
      method: 'DELETE', body: JSON.stringify({ ids: ['frame-1', 'frame-2'], request_id: 'request-2', confirm_count: 2 }),
    })])
  })
})

describe('video upload requests', () => {
  beforeEach(() => vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, status: 200 })))
  it('sends selected browser files as multipart form data', async () => {
    class FakeXMLHttpRequest {
      static instance: FakeXMLHttpRequest
      upload: { onprogress?: (event: { lengthComputable: boolean; loaded: number; total: number }) => void } = {}
      status = 202
      responseText = JSON.stringify({ job_id: 'job-1', uploaded_count: 1, filenames: ['camera.mp4'] })
      method = ''
      url = ''
      body?: FormData
      onload?: () => void
      onerror?: () => void
      constructor() { FakeXMLHttpRequest.instance = this }
      open(method: string, url: string) { this.method = method; this.url = url }
      send(body: FormData) {
        this.body = body
        this.upload.onprogress?.({ lengthComputable: true, loaded: 5, total: 10 })
        this.onload?.()
      }
    }
    vi.stubGlobal('XMLHttpRequest', FakeXMLHttpRequest)
    const file = new File(['video'], 'camera.mp4', { type: 'video/mp4' })
    const onProgress = vi.fn()

    await api.uploadVideos('inspection', 'collection-1', [file], undefined, onProgress)

    const request = FakeXMLHttpRequest.instance
    expect(request.method).toBe('POST')
    expect(request.url).toBe('/api/video-collections/upload')
    expect(request.body).toBeInstanceOf(FormData)
    expect(request.body?.get('task_id')).toBe('inspection')
    expect(request.body?.get('collection_id')).toBe('collection-1')
    expect(request.body?.getAll('files')).toEqual([file])
    expect(request.body?.get('extract')).toBeNull()
    expect(onProgress).toHaveBeenCalledWith(50)
  })

  it('sends frame extraction settings with an uploading batch', async () => {
    class FakeXMLHttpRequest {
      static instance: FakeXMLHttpRequest
      upload: { onprogress?: (event: { lengthComputable: boolean; loaded: number; total: number }) => void } = {}
      status = 202
      responseText = JSON.stringify({ job_id: 'job-2', uploaded_count: 1, filenames: ['camera.mp4'], batch_id: 'frames-1' })
      method = ''
      url = ''
      body?: FormData
      onload?: () => void
      onerror?: () => void
      constructor() { FakeXMLHttpRequest.instance = this }
      open(method: string, url: string) { this.method = method; this.url = url }
      send(body: FormData) { this.body = body; this.onload?.() }
    }
    vi.stubGlobal('XMLHttpRequest', FakeXMLHttpRequest)
    const file = new File(['video'], 'camera.mp4', { type: 'video/mp4' })

    await api.uploadVideos('inspection', 'collection-1', [file], {
      batchId: 'frames-1',
      extract: true,
      params: { interval: 0.5, quality: 92, startSeconds: 10, endSeconds: 40, maxFrames: 120 },
    })

    const body = FakeXMLHttpRequest.instance.body
    expect(body?.get('extract')).toBe('true')
    expect(body?.get('batch_id')).toBe('frames-1')
    expect(body?.get('interval')).toBe('0.5')
    expect(body?.get('quality')).toBe('92')
    expect(body?.get('start_seconds')).toBe('10')
    expect(body?.get('end_seconds')).toBe('40')
    expect(body?.get('max_frames')).toBe('120')
  })

  it('leaves unset frame extraction bounds out of the upload form', async () => {
    class FakeXMLHttpRequest {
      static instance: FakeXMLHttpRequest
      upload: { onprogress?: (event: { lengthComputable: boolean; loaded: number; total: number }) => void } = {}
      status = 202
      responseText = JSON.stringify({ job_id: 'job-3', uploaded_count: 1, filenames: ['camera.mp4'], batch_id: 'frames-2' })
      method = ''
      url = ''
      body?: FormData
      onload?: () => void
      onerror?: () => void
      constructor() { FakeXMLHttpRequest.instance = this }
      open(method: string, url: string) { this.method = method; this.url = url }
      send(body: FormData) { this.body = body; this.onload?.() }
    }
    vi.stubGlobal('XMLHttpRequest', FakeXMLHttpRequest)
    const file = new File(['video'], 'camera.mp4', { type: 'video/mp4' })

    await api.uploadVideos('inspection', 'collection-1', [file], {
      batchId: 'frames-2',
      extract: true,
      params: { interval: 1, quality: 95, startSeconds: null, endSeconds: null, maxFrames: null },
    })

    const body = FakeXMLHttpRequest.instance.body
    expect(body?.get('start_seconds')).toBeNull()
    expect(body?.get('end_seconds')).toBeNull()
    expect(body?.get('max_frames')).toBeNull()
  })

  it('appends videos and extraction settings to an existing batch', async () => {
    class FakeXMLHttpRequest {
      static instance: FakeXMLHttpRequest
      upload: { onprogress?: (event: { lengthComputable: boolean; loaded: number; total: number }) => void } = {}
      status = 202
      responseText = JSON.stringify({ job_id: 'job-append', uploaded_count: 1, filenames: ['more.mp4'] })
      method = ''
      url = ''
      body?: FormData
      onload?: () => void
      onerror?: () => void
      constructor() { FakeXMLHttpRequest.instance = this }
      open(method: string, url: string) { this.method = method; this.url = url }
      send(body: FormData) { this.body = body; this.onload?.() }
    }
    vi.stubGlobal('XMLHttpRequest', FakeXMLHttpRequest)
    const file = new File(['video'], 'more.mp4', { type: 'video/mp4' })

    await api.appendBatchVideos('batch-1', [file], {
      interval: 1.5, quality: 88, startSeconds: 5, endSeconds: 90, maxFrames: 240,
    })

    const request = FakeXMLHttpRequest.instance
    expect(request.method).toBe('POST')
    expect(request.url).toBe('/api/frame-batches/batch-1/videos')
    expect(request.body?.getAll('files')).toEqual([file])
    expect(request.body?.get('interval')).toBe('1.5')
    expect(request.body?.get('quality')).toBe('88')
    expect(request.body?.get('start_seconds')).toBe('5')
    expect(request.body?.get('end_seconds')).toBe('90')
    expect(request.body?.get('max_frames')).toBe('240')
  })

  it('leaves unset frame bounds out when appending videos', async () => {
    class FakeXMLHttpRequest {
      static instance: FakeXMLHttpRequest
      upload: { onprogress?: (event: { lengthComputable: boolean; loaded: number; total: number }) => void } = {}
      status = 202
      responseText = JSON.stringify({ job_id: 'job-append-2', uploaded_count: 1, filenames: ['more.mp4'] })
      method = ''
      url = ''
      body?: FormData
      onload?: () => void
      onerror?: () => void
      constructor() { FakeXMLHttpRequest.instance = this }
      open(method: string, url: string) { this.method = method; this.url = url }
      send(body: FormData) { this.body = body; this.onload?.() }
    }
    vi.stubGlobal('XMLHttpRequest', FakeXMLHttpRequest)
    const file = new File(['video'], 'more.mp4', { type: 'video/mp4' })

    await api.appendBatchVideos('batch-1', [file], {
      interval: 1, quality: 95, startSeconds: null, endSeconds: null, maxFrames: null,
    })

    const body = FakeXMLHttpRequest.instance.body
    expect(body?.get('interval')).toBe('1')
    expect(body?.get('quality')).toBe('95')
    expect(body?.get('start_seconds')).toBeNull()
    expect(body?.get('end_seconds')).toBeNull()
    expect(body?.get('max_frames')).toBeNull()
  })
})

describe('cloud file upload requests', () => {
  beforeEach(() => vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, status: 200 })))
  afterEach(() => vi.unstubAllGlobals())

  class FakeXMLHttpRequest {
    static instance: FakeXMLHttpRequest
    upload: { onprogress?: (event: { lengthComputable: boolean; loaded: number; total: number }) => void } = {}
    status = 201
    responseText = '{}'
    method = ''
    url = ''
    body?: FormData
    onload?: () => void
    onerror?: () => void
    constructor() { FakeXMLHttpRequest.instance = this }
    open(method: string, url: string) { this.method = method; this.url = url }
    send(body: FormData) { this.body = body; this.onload?.() }
  }

  it('uploads an annotation ZIP instead of sending a browser-local path', async () => {
    vi.stubGlobal('XMLHttpRequest', FakeXMLHttpRequest)
    const file = new File(['zip'], 'annotations.zip', { type: 'application/zip' })

    await api.uploadAnnotations('lights', file, 'lights-project', '1')

    const request = FakeXMLHttpRequest.instance
    expect(request.url).toBe('/api/annotation-imports/upload')
    expect(request.body?.get('task_id')).toBe('lights')
    expect(request.body?.get('file')).toBe(file)
  })

  it('uploads inference media with its run configuration', async () => {
    vi.stubGlobal('XMLHttpRequest', FakeXMLHttpRequest)
    const file = new File(['image'], 'sample.jpg', { type: 'image/jpeg' })

    await api.uploadInferenceRun({ model_version_id: 'model-1', mode: 'image', runtime: 'pt', confidence: 0.25 }, [file])

    const request = FakeXMLHttpRequest.instance
    expect(request.url).toBe('/api/inference-runs/upload')
    expect(request.body?.get('model_version_id')).toBe('model-1')
    expect(request.body?.getAll('files')).toEqual([file])
  })

  it('uploads inference media for an imported test model', async () => {
    vi.stubGlobal('XMLHttpRequest', FakeXMLHttpRequest)
    const file = new File(['image'], 'sample.jpg', { type: 'image/jpeg' })

    await api.uploadInferenceRun({ imported_model_id: 'imported-1', mode: 'image', runtime: 'onnx', confidence: 0.25 }, [file])

    const request = FakeXMLHttpRequest.instance
    expect(request.body?.get('imported_model_id')).toBe('imported-1')
    expect(request.body?.get('model_version_id')).toBeNull()
  })

  it('uploads and lists reusable test models', async () => {
    vi.stubGlobal('XMLHttpRequest', FakeXMLHttpRequest)
    const file = new File(['weights'], 'trial.onnx', { type: 'application/octet-stream' })

    await api.uploadImportedModel({ name: 'trial', task_type: 'segment', class_names: ['tag'] }, file)

    expect(FakeXMLHttpRequest.instance.url).toBe('/api/imported-models')
    expect(FakeXMLHttpRequest.instance.body?.get('file')).toBe(file)
    expect(FakeXMLHttpRequest.instance.body?.get('class_names')).toBe('["tag"]')
  })

  it('uploads a custom training weight with its run configuration', async () => {
    vi.stubGlobal('XMLHttpRequest', FakeXMLHttpRequest)
    const file = new File(['weights'], 'custom.pt', { type: 'application/octet-stream' })

    await api.createTrainingRunWithWeight({
      name: 'custom', task_type: 'detect', dataset_release_id: 'dataset-1', base_model: '',
      epochs: 10, batch: 2, image_size: 640, device: 'cpu', selected_classes: ['light'], class_aliases: {},
      preset_id: 'custom', patience: 0, optimizer: 'AdamW', close_mosaic: 4, augment_profile: 'standard',
      augmentation: { mosaic: 0.8, mixup: 0.1 },
    }, file)

    const request = FakeXMLHttpRequest.instance
    expect(request.url).toBe('/api/training-runs/upload')
    expect(request.body?.get('selected_classes')).toBe('["light"]')
    expect(request.body?.get('preset_id')).toBe('custom')
    expect(request.body?.get('patience')).toBe('0')
    expect(request.body?.get('optimizer')).toBe('AdamW')
    expect(request.body?.get('close_mosaic')).toBe('4')
    expect(request.body?.get('augment_profile')).toBe('standard')
    expect(request.body?.get('augmentation')).toBe('{"mosaic":0.8,"mixup":0.1}')
    expect(request.body?.get('base_model_file')).toBe(file)
  })
})

describe('video collection pagination', () => {
  afterEach(() => vi.unstubAllGlobals())
  it('encodes server-side filters and page options', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      headers: { get: () => 'application/json' },
      json: () => Promise.resolve({ items: [], total: 0, page: 2, page_size: 12, stage_counts: {} }),
    })
    vi.stubGlobal('fetch', fetchMock)
    await api.collectionOverviewsPage({ page: 2, page_size: 12, q: '路口 A', task_id: 'task/1', stage: 'ready', sort: 'recent_created' })
    const url = new URL(fetchMock.mock.calls[0][0], 'http://localhost')
    expect(url.pathname).toBe('/api/video-collections/overview/page')
    expect(Object.fromEntries(url.searchParams)).toEqual({ page: '2', page_size: '12', q: '路口 A', task_id: 'task/1', stage: 'ready', sort: 'recent_created' })
  })
})

it('sends upload weight source and confirmation in multipart form', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, status: 200 }))
  class FakeWeightRequest {
    static instance: FakeWeightRequest
    upload = {}
    status = 201
    responseText = '{}'
    body?: FormData
    onload?: () => void
    onerror?: () => void
    constructor() { FakeWeightRequest.instance = this }
    open() {}
    send(body: FormData) { this.body = body; this.onload?.() }
  }
  vi.stubGlobal('XMLHttpRequest', FakeWeightRequest)
  await api.createTrainingRunWithWeight({ name: 'run', task_type: 'detect', dataset_release_id: 'r', base_model: '', epochs: 20, batch: 1, image_size: 640, device: 'cpu', selected_classes: ['a'], class_aliases: {}, weight_mapping_confirmed: true }, new File(['x'], 'model.pt'))
  expect(FakeWeightRequest.instance.body?.get('base_weight_source')).toBe('upload')
  expect(FakeWeightRequest.instance.body?.get('weight_mapping_confirmed')).toBe('true')
  vi.unstubAllGlobals()
})


describe('training weight candidate requests', () => {
  afterEach(() => vi.unstubAllGlobals())
  it('requests candidates and sends mapping fields', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, headers: { get: () => 'application/json' }, json: async () => [] })
    vi.stubGlobal('fetch', fetchMock)
    const input = { dataset_release_id: 'r 1', selected_classes: ['a'], class_aliases: { a: 'A' }, base_weight_source: 'history_run' as const, base_weight_ref: 'old' }
    await api.getTrainingWeightCandidates('r 1')
    await api.checkTrainingWeightMapping(input)
    expect(fetchMock.mock.calls[0][0]).toBe('/api/training-weight-candidates?dataset_release_id=r%201')
    expect(fetchMock.mock.calls[1][0]).toBe('/api/training-weight-mapping/check')
    expect(JSON.parse(fetchMock.mock.calls[1][1].body)).toEqual(input)
  })
})

it('requests one bounded page of mixed inference source items', async () => {
  const fetchMock = vi.fn().mockResolvedValue({ ok: true, headers: { get: () => 'application/json' }, json: async () => ({ items: [], total: 0 }) })
  vi.stubGlobal('fetch', fetchMock)
  await api.getInferenceRunItems('run 1', 2, 50, 50)
  expect(fetchMock.mock.calls[0][0]).toBe('/api/inference-runs/run%201/items?source_index=2&offset=50&limit=50')
  vi.unstubAllGlobals()
})


describe('uploaded weight inspection request', () => {
  afterEach(() => vi.unstubAllGlobals())
  it('sends the actual file and selected classes to the multipart check endpoint', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, headers: { get: () => 'application/json' }, json: async () => ({ status: 'compatible' }) })
    vi.stubGlobal('fetch', fetchMock)
    const file = new File(['checkpoint'], 'weight.pt')
    await api.checkTrainingWeightMappingUpload({ dataset_release_id: 'r', selected_classes: ['a'], class_aliases: { a: 'A' } }, file)
    expect(fetchMock.mock.calls[0][0]).toBe('/api/training-weight-mapping/check-upload')
    const form = fetchMock.mock.calls[0][1].body as FormData
    expect(form.get('file')).toBe(file)
    expect(JSON.parse(String(form.get('selected_classes')))).toEqual(['a'])
    expect(JSON.parse(String(form.get('class_aliases')))).toEqual({ a: 'A' })
  })
})
