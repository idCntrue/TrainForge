const assert = require('node:assert/strict')
const { chromium } = require('playwright')

const baseUrl = process.env.FRONTEND_TEST_URL || 'http://127.0.0.1:5183'
const tasks = [
  { id: 'segment-task', task_type: 'segment', classes: ['door'], class_display_names: {}, annotation_format: 'yolo-seg' },
  { id: 'detect-task', task_type: 'detect', classes: ['sign'], class_display_names: {}, annotation_format: 'yolo-detect' },
]
const releases = tasks.map((task) => ({
  id: 'dataset-' + task.id, task_id: task.id, status: 'published', display_name: task.id,
  version: '1.0.0', split_counts: { train: 3, val: 1, test: 1 }, actual_ratios: {}, created_at: '2026-10-08',
}))
const frame = { id: 'frame-1', filename: 'feedback.jpg', stored_path: 'feedback.jpg', timestamp_ms: 0, frame_index: 0, video_id: 'source-1' }
const annotation = { frame_id: frame.id, task_id: 'segment-task', task_type: 'segment', image_path: frame.stored_path, width: 100, height: 100, status: 'pending', revision: 0, classes: ['door'], shapes: [], shape_count: 0 }

async function main() {
  const browser = await chromium.launch({ headless: true, ...(process.env.BROWSER_EXECUTABLE ? { executablePath: process.env.BROWSER_EXECUTABLE } : {}) })
  try {
    const context = await browser.newContext({ viewport: { width: 1440, height: 960 } })
    const page = await context.newPage()
    page.setDefaultTimeout(10000)
    const errors = []
    page.on('pageerror', (error) => errors.push(error.message))
    let frameStatus = 'candidate'
    let rejectSave = false
    let finishSave
    const saveBodies = []
    const trainingPosts = []
    await context.route('**/api/**', async (route) => {
      const request = route.request()
      const pathname = new URL(request.url()).pathname.replace(/^\/api/, '')
      let status = 200
      let data = {}
      if (/content|thumbnail/.test(pathname)) {
        await route.fulfill({ contentType: 'image/png', body: Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a0HoAAAAASUVORK5CYII=', 'base64') })
        return
      }
      if (pathname === '/dashboard') data = { tasks: 2, video_collections: 1, video_assets: 1, frame_batches: 1, annotation_exports: 1, dataset_releases: 2 }
      else if (pathname === '/tasks') data = tasks
      else if (pathname === '/video-collections') data = [{ id: 'collection-1', task_id: 'segment-task', asset_count: 1, total_size_bytes: 100 }]
      else if (pathname === '/dataset-releases') data = releases
      else if (pathname === '/health') data = { status: 'ok', disk: { total: 1e12, used: 1e9, free: 9e11 }, gpu: { available: false }, versions: {}, active_jobs: {}, database: {} }
      else if (pathname === '/frame-batches') data = [{ id: 'feedback', collection_id: 'collection-1' }]
      else if (pathname.endsWith('/frames')) data = { items: [{ ...frame, status: frameStatus }], page: 1, page_size: 60, total: 1, status_counts: { candidate: frameStatus === 'candidate' ? 1 : 0, selected: frameStatus === 'selected' ? 1 : 0, rejected: 0, duplicate: 0 } }
      else if (pathname.endsWith('/duplicates')) data = []
      else if (pathname === '/recycle-bin/summary') data = { item_count: 0, total_size_bytes: 0, expired_count: 0 }
      else if (pathname.endsWith('/selection')) {
        const body = request.postDataJSON()
        saveBodies.push(body)
        await new Promise((resolve) => { finishSave = resolve })
        if (rejectSave) { status = 409; data = { detail: '模拟保存失败' } }
        else frameStatus = body.selections[frame.filename]
      }
      else if (pathname === '/annotation-images/sync') data = { synced_count: 1, total_count: 1 }
      else if (pathname === '/annotation-images') data = { items: [annotation], page: 1, page_size: 30, total: 1, status_counts: { pending: 1, annotated: 0, reviewed: 0 } }
      else if (pathname === '/annotation-images/frame-1') data = annotation
      else if (pathname === '/training-runs') {
        if (request.method() === 'POST') trainingPosts.push(request.postDataJSON())
        data = []
      }
      await route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(data) })
    })

    await page.goto(baseUrl + '/datasets')
    await page.locator('.ant-menu').getByText('数据筛选', { exact: true }).click()
    await page.locator('.image-card .ant-select').click()
    await page.locator('.ant-select-dropdown:visible').getByText('设为保留', { exact: true }).click()
    rejectSave = true
    await page.getByRole('button', { name: '保存并进入原生标注', exact: true }).click()
    await page.waitForFunction(() => document.querySelector('.review-batch-picker').closest('.interactive-panel').inert)
    assert.equal(await page.locator('.image-card .ant-select input').isDisabled(), true)
    assert.equal(await page.locator('.review-batch-picker .ant-select input').isDisabled(), true)
    assert.equal(await page.locator('.bulk-review-toolbar .ant-select').last().locator('input').isDisabled(), true)
    await page.locator('.ant-menu').getByText('数据集版本', { exact: true }).click()
    await page.getByText('正在保存筛选，请等待保存完成。', { exact: true }).waitFor()
    assert.equal(new URL(page.url()).pathname, '/review')
    await page.goBack()
    await page.waitForFunction(() => location.pathname === '/review' && history.state.position === 1)
    assert.equal(saveBodies.length, 1)
    finishSave()
    await page.getByText('筛选尚未保存，未进入标注；请重试保存。', { exact: true }).waitFor()
    assert.equal(await page.locator('.image-card .ant-select input').isDisabled(), false)
    await page.getByRole('button', { name: '保存本地筛选并同步 DB (1)', exact: true }).waitFor()
    assert.equal(new URL(page.url()).pathname, '/review')

    rejectSave = false
    const nextSave = page.waitForRequest((request) => request.url().endsWith('/selection') && request.method() === 'POST')
    await page.getByRole('button', { name: '保存并进入原生标注', exact: true }).click()
    await nextSave
    await page.waitForFunction(() => document.querySelector('.review-batch-picker').closest('.interactive-panel').inert)
    assert.equal(saveBodies.length, 2)
    finishSave()
    await page.getByRole('button', { name: '确认无目标并审核', exact: true }).waitFor()
    assert.equal(new URL(page.url()).searchParams.get('task_id'), 'segment-task')
    assert.deepEqual(saveBodies[1], { selections: { 'feedback.jpg': 'selected' } })

    for (const [taskId, expectedBatch, expectedLimit] of [['segment-task', '1', '1'], ['detect-task', '2', '4']]) {
      await page.goto(baseUrl + '/training?dataset_release_id=dataset-' + taskId + '&create=1')
      const drawer = page.locator('.training-creation-drawer')
      await drawer.getByText('基础设置', { exact: true }).waitFor()
      await drawer.locator('#name').fill('isolated-regression')
      await drawer.locator('#baseModel').fill(taskId === 'segment-task' ? 'yolo26s-seg.pt' : 'yolo26s.pt')
      await drawer.getByRole('button', { name: '下一步', exact: true }).click()
      assert.equal(await drawer.locator('#batch').inputValue(), expectedBatch)
      await drawer.getByText('当前任务 Batch 上限 ' + expectedLimit + '，图像尺寸上限 640。', { exact: true }).waitFor()
      await drawer.getByRole('button', { name: '上一步', exact: true }).click()
      await drawer.getByRole('button', { name: '下一步', exact: true }).click()
      assert.equal(await drawer.locator('#batch').inputValue(), expectedBatch)
    }
    assert.deepEqual(trainingPosts, [])
    assert.deepEqual(errors, [])
    console.log('PASS: save lock, navigation/back protection, failure/retry, segmentation/detection CPU defaults and wizard preservation; no real API or training used.')
  } finally {
    await browser.close()
  }
}

main().catch((error) => { console.error(error); process.exitCode = 1 })
