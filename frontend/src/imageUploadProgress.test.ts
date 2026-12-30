import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { api, imageImportFailures } from './api'
import { AUTH_EXPIRED_EVENT } from './api/client'
import { readFileSync } from 'node:fs'

class FakeUpload {
  static instances: FakeUpload[] = []
  upload: { onprogress?: (event: { lengthComputable: boolean; loaded: number; total: number }) => void; onload?: () => void } = {}
  onload?: () => void
  onerror?: () => void
  onabort?: () => void
  ontimeout?: () => void
  status = 0
  responseText = ''
  url = ''
  body?: FormData
  constructor() { FakeUpload.instances.push(this) }
  open(_method: string, url: string) { this.url = url }
  send(body: FormData) { this.body = body }
  respond(status: number, value: unknown) { this.status = status; this.responseText = typeof value === 'string' ? value : JSON.stringify(value); this.onload?.() }
}

let events: CustomEvent[]
beforeEach(() => {
  FakeUpload.instances = []; events = []
  vi.stubGlobal('XMLHttpRequest', FakeUpload)
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, status: 200 }))
  vi.stubGlobal('window', { dispatchEvent: (event: CustomEvent) => { events.push(event); return true } })
})
afterEach(() => vi.unstubAllGlobals())

describe('image upload transport', () => {
  const files = () => [new File(['abc'], 'a.jpg', { type: 'image/jpeg' })]
  const response = (status: number, code?: string) => new Response(JSON.stringify({ detail: code ? { code } : null }), { status, headers: { 'Content-Type': 'application/json' } })
  it('stops before upload when session preflight cannot reach the server', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('offline')))
    await expect(api.uploadImages('task', 'batch', files())).rejects.toThrow('无法连接服务器')
    expect(FakeUpload.instances).toHaveLength(0)
  })
  it('checks the session before opening an upload without refreshing a valid session', async () => {
    const fetchMock = vi.fn().mockResolvedValue(response(200))
    vi.stubGlobal('fetch', fetchMock)
    const pending = api.uploadImages('task', 'batch', files())
    expect(FakeUpload.instances).toHaveLength(0)
    await vi.waitFor(() => expect(FakeUpload.instances).toHaveLength(1))
    expect(fetchMock.mock.calls.map(([url]) => url)).toEqual(['/api/auth/me'])
    FakeUpload.instances[0].respond(200, {})
    await pending
  })
  it('refreshes an expired session before sending any upload bytes', async () => {
    const fetchMock = vi.fn().mockResolvedValueOnce(response(401, 'access_expired')).mockResolvedValueOnce(response(200)).mockResolvedValueOnce(response(200))
    vi.stubGlobal('fetch', fetchMock)
    const pending = api.uploadImages('task', 'batch', files())
    await vi.waitFor(() => expect(FakeUpload.instances).toHaveLength(1))
    expect(fetchMock.mock.calls.map(([url]) => url)).toEqual(['/api/auth/me', '/api/auth/refresh', '/api/auth/me'])
    FakeUpload.instances[0].respond(200, {})
    await pending
  })
  it.each(['session_expired', 'session_revoked', 'account_disabled'])('preflight blocks terminal session %s before upload', async (code) => {
    const fetchMock = vi.fn().mockResolvedValue(response(401, code))
    vi.stubGlobal('fetch', fetchMock)
    await expect(api.uploadImages('task', 'batch', files())).rejects.toMatchObject({ status: 401, message: '登录已过期，请重新登录' })
    expect(FakeUpload.instances).toHaveLength(0)
    expect(events.map(event => event.type)).toEqual([AUTH_EXPIRED_EVENT])
    expect(fetchMock).toHaveBeenCalledTimes(1)
  })
  it('preflight stops upload when refresh fails', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValueOnce(response(401, 'access_expired')).mockResolvedValueOnce(response(401, 'session_expired')))
    await expect(api.uploadImages('task', 'batch', files())).rejects.toThrow('登录已过期，请重新登录')
    expect(FakeUpload.instances).toHaveLength(0)
    expect(events.map(event => event.type)).toEqual([AUTH_EXPIRED_EVENT])
  })
  it('permits local deployments when the session endpoint is unavailable', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(response(404)))
    const pending = api.uploadImages('task', 'batch', files())
    await vi.waitFor(() => expect(FakeUpload.instances).toHaveLength(1))
    FakeUpload.instances[0].respond(200, {})
    await pending
  })
  it('diagnoses an interrupted upload after refreshing but never automatically resends it', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValueOnce(response(200)).mockResolvedValueOnce(response(401, 'access_expired')).mockResolvedValueOnce(response(401, 'access_expired')).mockResolvedValueOnce(response(200)).mockResolvedValueOnce(response(200)))
    const selected = files()
    const result = api.uploadImages('task', 'batch', selected).catch(error => error)
    await vi.waitFor(() => expect(FakeUpload.instances).toHaveLength(1))
    FakeUpload.instances[0].onerror?.()
    expect((await result).message).toContain('登录状态在传输过程中已更新')
    expect(FakeUpload.instances).toHaveLength(1)
    expect(FakeUpload.instances[0].body?.getAll('files')).toEqual(selected)
    expect(events).toHaveLength(0)
  })
  it('reports a network interruption without resending and keeps the files', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValueOnce(response(200)).mockRejectedValueOnce(new Error('offline')))
    const selected = files()
    const result = api.uploadImages('task', 'batch', selected).catch(error => error)
    await vi.waitFor(() => expect(FakeUpload.instances).toHaveLength(1))
    FakeUpload.instances[0].onerror?.()
    expect((await result).message).toContain('上传连接中断：请检查网络后重试，已选文件仍保留')
    expect(FakeUpload.instances).toHaveLength(1)
    expect(FakeUpload.instances[0].body?.getAll('files')).toEqual(selected)
  })
  it('reports timeout and keeps the upload available for retry', async () => {
    const selected = files()
    const result = api.uploadImages('task', 'batch', selected).catch(error => error)
    await vi.waitFor(() => expect(FakeUpload.instances).toHaveLength(1))
    FakeUpload.instances[0].ontimeout?.()
    expect((await result).message).toContain('已选文件仍保留')
    expect(FakeUpload.instances).toHaveLength(1)
  })
  it('leaves selected files in the video dialog and clears loading on failure', () => {
    const page = readFileSync('src/pages/videos/VideosPage.tsx', 'utf8')
    const submit = page.slice(page.indexOf('const submitUpload ='), page.indexOf('const openExtract ='))
    const failure = submit.slice(submit.indexOf('} catch (e)'))
    expect(failure).toContain('setUploadError(')
    expect(failure).toContain('setUploading(false)')
    expect(failure).not.toContain('setUploadFiles([])')
  })
  it('reports transfer progress and server processing before response', async () => {
    const progress = vi.fn(), phase = vi.fn()
    const pending = api.uploadImages('task', 'batch', files(), progress, phase)
    await vi.waitFor(() => expect(FakeUpload.instances).toHaveLength(1))
    const request = FakeUpload.instances[0]
    expect(request.url).toBe('/api/image-imports')
    request.upload.onprogress?.({ lengthComputable: true, loaded: 1, total: 2 })
    request.upload.onload?.()
    expect(progress.mock.calls.map(([value]) => value)).toEqual([50, 100])
    expect(phase).toHaveBeenLastCalledWith('processing')
    request.respond(201, { imported_count: 1, failures: [] })
    await expect(pending).resolves.toMatchObject({ imported_count: 1 })
  })
  it('announces renewal, resets progress and replays the same multipart body', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true }))
    const progress = vi.fn(), phase = vi.fn()
    const pending = api.uploadImages('task', 'batch', files(), progress, phase)
    await vi.waitFor(() => expect(FakeUpload.instances).toHaveLength(1))
    const first = FakeUpload.instances[0]
    first.upload.onprogress?.({ lengthComputable: true, loaded: 3, total: 4 })
    first.respond(401, { detail: { code: 'access_expired' } })
    await vi.waitFor(() => expect(FakeUpload.instances).toHaveLength(2))
    expect(progress).toHaveBeenLastCalledWith(0)
    expect(phase.mock.calls.map(([value]) => value)).toEqual(['uploading', 'renewing', 'uploading'])
    expect(FakeUpload.instances[1].body).toBe(first.body)
    FakeUpload.instances[1].respond(201, { imported_count: 1 })
    await expect(pending).resolves.toMatchObject({ imported_count: 1 })
  })
  it.each([false, true])('signals expired login when refresh or retry fails (refresh=%s)', async (refreshOk) => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: refreshOk }))
    const pending = api.uploadImages('task', 'batch', files())
    const result = pending.catch((error) => error)
    await vi.waitFor(() => expect(FakeUpload.instances).toHaveLength(1))
    FakeUpload.instances[0].respond(401, { detail: { code: 'access_expired' } })
    if (refreshOk) {
      await vi.waitFor(() => expect(FakeUpload.instances).toHaveLength(2))
      FakeUpload.instances[1].respond(401, { detail: { code: 'session_expired' } })
    }
    expect((await result).message).toBe('登录已过期，请重新登录')
    expect(events.map((event) => event.type)).toContain(AUTH_EXPIRED_EVENT)
  })
  it.each(['access_expired', 'unauthenticated'])('does not log out on a retryable second 401 (%s)', async (code) => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true }))
    const selected = files(), progress = vi.fn(), phase = vi.fn()
    const pending = api.uploadImages('task', 'batch', selected, progress, phase).catch((error) => error)
    await vi.waitFor(() => expect(FakeUpload.instances).toHaveLength(1))
    FakeUpload.instances[0].respond(401, { detail: { code: 'access_expired' } })
    await vi.waitFor(() => expect(FakeUpload.instances).toHaveLength(2))
    FakeUpload.instances[1].upload.onprogress?.({ lengthComputable: true, loaded: 1, total: 2 })
    FakeUpload.instances[1].respond(401, { detail: { code } })
    const error = await pending
    expect(error.message).toContain('已选文件仍保留')
    expect(error.detail.code).toBe(code)
    expect(events).toHaveLength(0)
    expect(selected).toHaveLength(1)
    expect(FakeUpload.instances[1].body?.getAll('files')).toEqual(selected)
    expect(phase.mock.calls.map(([value]) => value)).toEqual(['uploading', 'renewing', 'uploading'])
  })
  it('keeps a video upload retryable when the second request has a non-terminal 401', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true }))
    const video = new File(['video'], 'long.mp4', { type: 'video/mp4' })
    const progress = vi.fn(), phase = vi.fn()
    const pending = api.uploadVideos('task', 'collection', [video], undefined, progress, phase).catch((error) => error)
    await vi.waitFor(() => expect(FakeUpload.instances).toHaveLength(1))
    FakeUpload.instances[0].respond(401, { detail: { code: 'access_expired' } })
    await vi.waitFor(() => expect(FakeUpload.instances).toHaveLength(2))
    FakeUpload.instances[1].respond(401, { detail: { code: 'unauthenticated' } })
    const error = await pending
    expect(error.message).toContain('已选文件仍保留')
    expect(FakeUpload.instances[1].body?.getAll('files')).toEqual([video])
    expect(progress).toHaveBeenCalledWith(0)
    expect(phase).toHaveBeenCalledWith('renewing')
    expect(events).toHaveLength(0)
  })
  it.each(['session_expired', 'session_revoked', 'account_disabled'])('signals terminal 401 without retry (%s)', async (code) => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, status: 200 })
    vi.stubGlobal('fetch', fetchMock)
    const pending = api.uploadImages('task', 'batch', files()).catch((error) => error)
    await vi.waitFor(() => expect(FakeUpload.instances).toHaveLength(1))
    FakeUpload.instances[0].respond(401, { detail: { code } })
    expect((await pending).message).toBe('登录已过期，请重新登录')
    expect(events.map((event) => event.type)).toContain(AUTH_EXPIRED_EVENT)
    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(fetchMock.mock.calls[0][0]).toBe('/api/auth/me')
  })
  it('preserves structured validation failures and handles aborts', async () => {
    const first = api.uploadImages('task', 'batch', files()).catch((error) => error)
    await vi.waitFor(() => expect(FakeUpload.instances).toHaveLength(1))
    FakeUpload.instances[0].respond(422, { detail: { code: 'image_validation_failed', message: '图片校验失败', failures: [{ filename: 'a.jpg', reason: '损坏' }] } })
    expect(imageImportFailures(await first)).toEqual([{ filename: 'a.jpg', reason: '损坏' }])
    const second = api.uploadImages('task', 'batch', files()).catch((error) => error)
    await vi.waitFor(() => expect(FakeUpload.instances).toHaveLength(2))
    FakeUpload.instances[1].onabort?.()
    expect((await second).message).toContain('中断')
  })
  it('reports byte progress for an appended batch while retaining completed-file notifications', async () => {
    const completed = vi.fn(), transfer = vi.fn()
    const pending = api.appendBatchImages('batch', files(), completed, transfer)
    await vi.waitFor(() => expect(FakeUpload.instances).toHaveLength(1))
    const request = FakeUpload.instances[0]
    request.upload.onprogress?.({ lengthComputable: true, loaded: 1, total: 2 })
    expect(transfer).toHaveBeenCalledWith(50, 'uploading')
    request.upload.onload?.()
    expect(transfer).toHaveBeenLastCalledWith(100, 'processing')
    request.respond(200, { batch_id: 'batch', imported_count: 1, frames: [], failures: [] })
    await expect(pending).resolves.toMatchObject({ imported_count: 1 })
    expect(completed).toHaveBeenCalledWith(1, 1)
  })
  it('shows a useful message for a proxy 413 response', async () => {
    const pending = api.uploadImages('task', 'batch', files()).catch((error) => error)
    await vi.waitFor(() => expect(FakeUpload.instances).toHaveLength(1))
    FakeUpload.instances[0].respond(413, '<html>Request Entity Too Large</html>')
    expect((await pending).message).toContain('上传文件过大')
  })
})
