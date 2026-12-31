import { describe, expect, it, vi } from 'vitest'

import {
  canNavigateInferenceResults,
  includeInferenceItemsForPreview,
  frameDetailsTitle,
  canInspectInferenceRawOutput,
  clampInferenceResultIndex,
  formatRunDuration,
  getInferencePreviewKind,
  historyStatusParam,
  inferenceModeLabel,
  inferenceModelStatusLabel,
  inferenceStatusLabel,
  pageAfterDelete,
  selectInitialInferenceModel,
  selectModelForTask,
  canSelectInference,
  inferenceActionText,
  submitInferenceBatch,
} from './inferencePresentation'

const publishedModels = [
  { id: 'segment-model', task: 'segment' as const },
  { id: 'detect-model', task: 'detect' as const },
]

it('loads mixed preview as a summary while keeping existing modes unchanged', () => {
  expect(includeInferenceItemsForPreview('mixed')).toBe(false)
  expect(includeInferenceItemsForPreview('video')).toBe(true)
  expect(includeInferenceItemsForPreview('image')).toBe(true)
})

it('distinguishes the current page from the total video frame count', () => {
  expect(frameDetailsTitle(50, 101, true)).toBe('逐帧检出明细（当前页 50 / 共 101 帧）')
  expect(frameDetailsTitle(8, 8, false)).toBe('逐帧检出明细（8 帧）')
  expect(frameDetailsTitle(1, null, true)).toContain('共 — 帧')
})

describe('inference model selection', () => {
  it('selects the available segment model when detect has no published model', () => {
    expect(selectInitialInferenceModel(publishedModels.slice(0, 1), 'detect')).toEqual({
      task: 'segment',
      modelId: 'segment-model',
    })
  })

  it('keeps detect selected when a published detect model exists', () => {
    expect(selectInitialInferenceModel(publishedModels, 'detect')).toEqual({
      task: 'detect',
      modelId: 'detect-model',
    })
  })

  it('keeps the preferred task without selecting a model when none are published', () => {
    expect(selectInitialInferenceModel([], 'detect')).toEqual({
      task: 'detect',
      modelId: undefined,
    })
  })

  it('selects only a model compatible with the requested task', () => {
    expect(selectModelForTask(publishedModels, 'segment')).toBe('segment-model')
    expect(selectModelForTask(publishedModels.slice(1), 'segment')).toBeUndefined()
  })
})

describe('inference result preview', () => {
  it('opens the inspector when either raw output or a capture explanation exists', () => {
    expect(canInspectInferenceRawOutput({ outputs: [], previewLimit: 256 })).toBe(true)
    expect(canInspectInferenceRawOutput(undefined, 'ONNX Runtime session is unavailable')).toBe(true)
    expect(canInspectInferenceRawOutput()).toBe(false)
  })

  it('does not render media when the runner returned no artifact', () => {
    expect(getInferencePreviewKind('image', undefined)).toBe('none')
  })

  it('renders video runs with native video controls', () => {
    expect(getInferencePreviewKind('video', 'inference/result.mp4')).toBe('video')
  })

  it('renders image and batch runs as images', () => {
    expect(getInferencePreviewKind('image', 'inference/result.jpg')).toBe('image')
    expect(getInferencePreviewKind('batch', 'inference/result.jpg')).toBe('image')
  })
})

describe('inference result navigation', () => {
  it('clamps the active result to the available range', () => {
    expect(clampInferenceResultIndex(-1, 3)).toBe(0)
    expect(clampInferenceResultIndex(1, 3)).toBe(1)
    expect(clampInferenceResultIndex(5, 3)).toBe(2)
    expect(clampInferenceResultIndex(5, 0)).toBe(0)
  })

  it('only enables navigation for multi-image batch results', () => {
    expect(canNavigateInferenceResults('batch', 3)).toBe(true)
    expect(canNavigateInferenceResults('batch', 1)).toBe(false)
    expect(canNavigateInferenceResults('image', 3)).toBe(false)
    expect(canNavigateInferenceResults('video', 3)).toBe(false)
  })
})

describe('inference history presentation', () => {
  it('allows only finished runs to be selected and explains destructive actions', () => {
    expect(canSelectInference('running')).toBe(false)
    expect(canSelectInference('queued')).toBe(false)
    expect(canSelectInference('failed')).toBe(true)
    expect(inferenceActionText('archive', 2)).toContain('输出文件保留')
    expect(inferenceActionText('unarchive', 2)).toContain('移回推理历史')
    expect(inferenceActionText('delete', 2)).toContain('不可恢复')
    expect(historyStatusParam('archived')).toBeUndefined()
  })

  it('passes selected ids and requested operation to the batch endpoint', async () => {
    const batchInferenceAction = vi.fn().mockResolvedValue({ succeeded: 2 })
    await submitInferenceBatch({ batchInferenceAction }, ['a', 'b'], 'unarchive')
    expect(batchInferenceAction).toHaveBeenCalledWith(['a', 'b'], 'unarchive')
  })
  it('labels run statuses without borrowing training wording', () => {
    expect(inferenceStatusLabel('running')).toBe('推理中')
    expect(inferenceStatusLabel('completed')).toBe('已完成')
    expect(inferenceStatusLabel('interrupted')).toBe('已中断')
    expect(inferenceStatusLabel('weird')).toBe('weird')
  })

  it('labels model statuses in Chinese for the picker', () => {
    expect(inferenceModelStatusLabel('published')).toBe('已发布')
    expect(inferenceModelStatusLabel('candidate')).toBe('候选')
    expect(inferenceModelStatusLabel('blocked')).toBe('已阻断')
    expect(inferenceModelStatusLabel('archived')).toBe('已归档')
  })

  it('labels run modes', () => {
    expect(inferenceModeLabel('image')).toBe('单张图片')
    expect(inferenceModeLabel('batch')).toBe('批量图片')
    expect(inferenceModeLabel('video')).toBe('视频')
  })

  it('maps history filters onto server-side status params', () => {
    expect(historyStatusParam('all')).toBeUndefined()
    expect(historyStatusParam('completed')).toBe('completed')
    expect(historyStatusParam('active')).toBe('queued,running')
    expect(historyStatusParam('finished')).toBe('failed,cancelled,interrupted')
  })

  it('steps back a page when the last row of a page is deleted', () => {
    // 21 条、每页 10 条：第 3 页只有 1 条，删掉后应回到第 2 页
    expect(pageAfterDelete(3, 21, 10)).toBe(2)
    // 页面仍有剩余记录时留在原页
    expect(pageAfterDelete(2, 21, 10)).toBe(2)
    // 删掉最后一条记录仍停在第 1 页
    expect(pageAfterDelete(1, 1, 10)).toBe(1)
    expect(pageAfterDelete(1, 0, 10)).toBe(1)
  })

  it('formats run durations from created/finished timestamps', () => {
    expect(formatRunDuration('2026-11-20T10:00:00Z', '2026-11-20T10:00:04.5Z')).toBe('4.5 秒')
    expect(formatRunDuration('2026-11-20T10:00:00Z', '2026-11-20T10:00:42Z')).toBe('42 秒')
    expect(formatRunDuration('2026-11-20T10:00:00Z', '2026-11-20T10:02:05Z')).toBe('2 分 5 秒')
    // 未结束或时间非法时不编造耗时
    expect(formatRunDuration('2026-11-20T10:00:00Z', null)).toBe('—')
    expect(formatRunDuration(undefined, '2026-11-20T10:00:00Z')).toBe('—')
    expect(formatRunDuration('oops', '2026-11-20T10:00:00Z')).toBe('—')
    expect(formatRunDuration('2026-11-20T10:00:00Z', '2026-11-20T09:00:00Z')).toBe('—')
  })
})
