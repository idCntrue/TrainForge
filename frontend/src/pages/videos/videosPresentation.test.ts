import { describe, expect, it } from 'vitest'

import type { VideoCollectionOverview } from '../../api'
import {
  batchExtractSummary,
  collectionAnnotation,
  collectionKind,
  collectionNextStep,
  collectionProgress,
  collectionStage,
  collectionStepRail,
  collectionTotals,
  deleteCollectionWarning,
  filterCollections,
  frameExtractDefaults,
  frameExtractParams,
  frameExtractValidationError,
  intervalFrameHint,
  suggestBatchId,
  suggestCollectionId,
  suggestImageBatchId,
} from './videosPresentation'

const row = (overrides: Partial<VideoCollectionOverview> = {}): VideoCollectionOverview => ({
  id: 'batch-1',
  task_id: 'inspection',
  asset_count: 0,
  total_size_bytes: 0,
  created_at: '2026-11-01T00:00:00Z',
  video_count: 0,
  image_count: 0,
  frame_batches: 0,
  latest_batch_id: null,
  latest_batch_at: null,
  frame_total: 0,
  frame_selected: 0,
  frame_rejected: 0,
  frame_candidate: 0,
  preview_frame_id: null,
  asset_names: [],
  annotation_total: 0,
  annotation_pending: 0,
  annotation_annotated: 0,
  annotation_reviewed: 0,
  ...overrides,
})

/** 一组已经筛选完、等待标注的素材。 */
const screened = (overrides: Partial<VideoCollectionOverview> = {}) => row({
  asset_count: 2,
  video_count: 2,
  frame_batches: 1,
  latest_batch_id: 'frames-9',
  frame_total: 10,
  frame_selected: 10,
  ...overrides,
})

describe('collectionKind', () => {
  it('separates video, image, mixed and empty batches', () => {
    expect(collectionKind(row())).toBe('empty')
    expect(collectionKind(row({ asset_count: 3, video_count: 3 }))).toBe('video')
    expect(collectionKind(row({ asset_count: 3, image_count: 3 }))).toBe('image')
    expect(collectionKind(row({ asset_count: 3, video_count: 2, image_count: 1 }))).toBe('mixed')
  })
})

describe('collectionStage', () => {
  it('walks the pipeline in order', () => {
    expect(collectionStage(row())).toBe('empty')
    expect(collectionStage(row({ asset_count: 2, video_count: 2 }))).toBe('need-extract')
    expect(collectionStage(row({ asset_count: 2, video_count: 2, frame_batches: 1, frame_total: 0 }))).toBe('need-extract')
    const pendingRail = collectionStepRail(row({ asset_count: 2, video_count: 2, frame_batches: 1, frame_total: 0 }))
    expect(pendingRail[1]).toMatchObject({ value: '0 张', state: 'current' })
    expect(pendingRail[2].value).toBe('—')
    expect(collectionStage(row({ asset_count: 2, video_count: 2, frame_batches: 1, frame_total: 10, frame_candidate: 4, frame_selected: 6 }))).toBe('need-screen')
    expect(collectionStage(screened())).toBe('ready')
    expect(collectionStage(screened({ annotation_annotated: 4 }))).toBe('annotating')
    expect(collectionStage(screened({ annotation_reviewed: 10 }))).toBe('done')
    expect(collectionStage(row({ asset_count: 2, video_count: 2, frame_batches: 1, frame_total: 10, frame_rejected: 10 }))).toBe('all-rejected')
  })
})

describe('collectionProgress', () => {
  it('reports selected, excluded, pending and percent', () => {
    expect(collectionProgress(row({ frame_total: 100, frame_selected: 40, frame_rejected: 50, frame_candidate: 10 })))
      .toEqual({ total: 100, selected: 40, excluded: 50, pending: 10, percent: 40 })
  })

  it('handles a batch without frames', () => {
    expect(collectionProgress(row()).percent).toBe(0)
  })
})

describe('collectionAnnotation', () => {
  it('counts annotated and reviewed against the kept images', () => {
    expect(collectionAnnotation(row({ frame_selected: 10, annotation_annotated: 3, annotation_reviewed: 5 })))
      .toEqual({ total: 10, annotated: 3, reviewed: 5, pending: 2, percent: 80 })
  })

  it('never overflows past the kept images', () => {
    expect(collectionAnnotation(row({ frame_selected: 2, annotation_annotated: 5 })).percent).toBe(100)
  })
})

describe('collectionStepRail', () => {
  it('marks each stage done, current or todo', () => {
    const rail = collectionStepRail(row({ asset_count: 1, video_count: 1 }))
    expect(rail.map((cell) => cell.state)).toEqual(['done', 'current', 'todo', 'todo'])

    const screening = collectionStepRail(row({
      asset_count: 1,
      video_count: 1,
      frame_batches: 1,
      frame_total: 10,
      frame_candidate: 4,
      frame_selected: 6,
    }))
    expect(screening.map((cell) => cell.state)).toEqual(['done', 'done', 'current', 'todo'])

    const done = collectionStepRail(screened({ annotation_reviewed: 10 }))
    expect(done.map((cell) => cell.state)).toEqual(['done', 'done', 'done', 'done'])
    expect(done[2].value).toBe('10/10 保留')
    expect(done[3].value).toBe('10/10 完成')
  })
})

describe('collectionNextStep', () => {
  it('points at the next action and carries the batch handoff', () => {
    expect(collectionNextStep(row()).action).toBe('upload')
    expect(collectionNextStep(row({ asset_count: 1, video_count: 1 })).label).toBe('生成图片')

    const screening = collectionNextStep(row({
      asset_count: 1,
      video_count: 1,
      frame_batches: 1,
      latest_batch_id: 'frames-9',
      frame_total: 10,
      frame_candidate: 3,
      frame_selected: 7,
    }))
    expect(screening.action).toBe('review')
    expect(screening.search).toContain('batch=frames-9')

    expect(collectionNextStep(screened()).action).toBe('annotate')
    expect(collectionNextStep(screened({ annotation_annotated: 2 })).label).toBe('继续标注')
    expect(collectionNextStep(screened({ annotation_reviewed: 10 })).label).toBe('查看标注')
    expect(collectionNextStep(row({ asset_count: 1, video_count: 1, frame_batches: 1, frame_total: 5, frame_rejected: 5 })).label).toBe('重新生成图片')
  })
})

describe('collectionTotals', () => {
  it('sums batches, files, frames, screening and annotation', () => {
    const totals = collectionTotals([
      row({ asset_count: 6, video_count: 6, total_size_bytes: 100, frame_batches: 1, frame_total: 60, frame_selected: 40, frame_candidate: 20 }),
      row({ id: 'batch-2', asset_count: 2, video_count: 2, total_size_bytes: 50 }),
      screened({ id: 'batch-3', annotation_reviewed: 10 }),
    ])
    expect(totals).toEqual({
      batches: 3,
      files: 10,
      bytes: 150,
      frames: 70,
      selected: 50,
      pending: 20,
      needExtract: 1,
      needScreen: 1,
      needAnnotate: 0,
      done: 1,
      annotated: 10,
    })
  })
})

describe('filterCollections', () => {
  const rows = [
    row({ id: 'line-a', task_id: 'inspection', asset_count: 4, video_count: 4, asset_names: ['LINE-A-01.mp4'] }),
    row({ id: 'images-2', task_id: 'signs', asset_count: 3, image_count: 3, frame_batches: 1, frame_total: 3, frame_selected: 3 }),
  ]

  it('matches id, task identifier and sampled file names', () => {
    expect(filterCollections(rows, { query: 'LINE-A-01' }).map((item) => item.id)).toEqual(['line-a'])
    expect(filterCollections(rows, { query: 'signs' }).map((item) => item.id)).toEqual(['images-2'])
  })

  it('matches the task display name through the provided map', () => {
    expect(filterCollections(rows, { query: '机场', taskNames: { inspection: '机场设备检测' } }).map((item) => item.id))
      .toEqual(['line-a'])
  })

  it('filters by task and stage', () => {
    expect(filterCollections(rows, { taskId: 'signs' }).map((item) => item.id)).toEqual(['images-2'])
    expect(filterCollections(rows, { stage: 'need-extract' }).map((item) => item.id)).toEqual(['line-a'])
    expect(filterCollections(rows, { stage: 'ready' }).map((item) => item.id)).toEqual(['images-2'])
  })
})

describe('generated identifiers', () => {
  it('builds readable collection, batch and image-batch ids from the clock', () => {
    const now = new Date(2026, 10, 20, 9, 5, 7)
    expect(suggestCollectionId('inspection', now)).toBe('inspection-20261120-0905')
    expect(suggestBatchId(now)).toBe('frames-20261120-090507')
    expect(suggestImageBatchId(now)).toBe('images-20261120-090507')
  })
})

describe('intervalFrameHint', () => {
  it('turns the interval into a rough frame count per minute', () => {
    expect(intervalFrameHint(1)).toBe('1 分钟视频约抽出 60 张图片')
    expect(intervalFrameHint(0.5)).toBe('1 分钟视频约抽出 120 张图片')
    expect(intervalFrameHint(0)).toBe('')
  })
})

describe('collection copy', () => {
  it('warns about what a delete removes', () => {
    expect(deleteCollectionWarning(row({ asset_count: 6, video_count: 6, frame_batches: 1, frame_total: 60 })))
      .toBe('该素材组包含 6 个素材文件、1 个图片批次（60 张图片）。')
    expect(deleteCollectionWarning(row())).toBe('该素材组目前是空的。')
  })
})

describe('frame extraction settings', () => {
  it('accepts the defaults and rejects impossible windows', () => {
    expect(frameExtractValidationError({ ...frameExtractDefaults })).toBeNull()
    expect(frameExtractValidationError({ interval: 0 })).toContain('间隔')
    expect(frameExtractValidationError({ interval: 1, quality: 0 })).toContain('画质')
    expect(frameExtractValidationError({ interval: 1, startSeconds: 30, endSeconds: 30 })).toContain('结束时间')
    expect(frameExtractValidationError({ interval: 1, endSeconds: 5, startSeconds: 8 })).toContain('结束时间')
    expect(frameExtractValidationError({ interval: 1, maxFrames: 0 })).toContain('最多张数')
    expect(frameExtractValidationError({ interval: 1, maxFrames: 2.5 })).toContain('最多张数')
  })

  it('drops empty optional fields instead of sending zeros', () => {
    expect(frameExtractParams({ interval: 1, quality: 95 })).toEqual({
      interval: 1,
      quality: 95,
      startSeconds: null,
      endSeconds: null,
      maxFrames: null,
    })
    expect(frameExtractParams({ interval: 0.5, quality: 90, startSeconds: 10, endSeconds: 40, maxFrames: 120 }))
      .toEqual({ interval: 0.5, quality: 90, startSeconds: 10, endSeconds: 40, maxFrames: 120 })
    expect(frameExtractParams({ interval: 1, quality: 95, startSeconds: 1.100000023841858 }).endSeconds).toBeNull()
    expect(frameExtractParams({ interval: 1, quality: 95, endSeconds: 1.100000023841858 }).endSeconds).toBe(1.1)
  })

  it('spells out what a finished batch was generated with', () => {
    expect(batchExtractSummary({
      interval_seconds: 1, jpeg_quality: 95, start_seconds: null, end_seconds: null, max_frames: null,
    })).toBe('每 1 秒一张 · 画质 95')
    expect(batchExtractSummary({
      interval_seconds: 0.5, jpeg_quality: 90, start_seconds: 30, end_seconds: 125, max_frames: 200,
    })).toBe('每 0.5 秒一张 · 区间 0:30–2:05 · 最多 200 张 · 画质 90')
    expect(batchExtractSummary({
      interval_seconds: 0.5, jpeg_quality: 95, start_seconds: 0.5, end_seconds: 1.1, max_frames: 2,
    })).toBe('每 0.5 秒一张 · 区间 0.5–1.1 秒 · 最多 2 张 · 画质 95')
    expect(batchExtractSummary({
      interval_seconds: 2, jpeg_quality: 95, start_seconds: 10, end_seconds: null, max_frames: null,
    })).toBe('每 2 秒一张 · 从 10 秒开始 · 画质 95')
    expect(batchExtractSummary({
      interval_seconds: null, jpeg_quality: null, start_seconds: null, end_seconds: null, max_frames: null,
    })).toBe('')
  })
})
