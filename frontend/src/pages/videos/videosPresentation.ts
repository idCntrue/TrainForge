import type { VideoCollectionOverview } from '../../api'
import { reviewHandoffSearch } from '../../workflowHandoff'

export type CollectionKind = 'video' | 'image' | 'mixed' | 'empty'
export type CollectionStage =
  | 'empty'
  | 'need-extract'
  | 'need-screen'
  | 'ready'
  | 'annotating'
  | 'done'
  | 'all-rejected'
export type StageFilter = 'all' | CollectionStage

export const collectionKindLabel: Record<CollectionKind, string> = {
  video: '视频',
  image: '图片',
  mixed: '视频与图片',
  empty: '空素材组',
}

export const collectionStageLabel: Record<CollectionStage, string> = {
  empty: '还没有素材',
  'need-extract': '待生成图片',
  'need-screen': '待筛选图片',
  ready: '待标注',
  annotating: '标注中',
  done: '已完成',
  'all-rejected': '图片全被排除',
}

/** 页面筛选按钮上的短标签，避免和状态列重复长句。 */
export const collectionStageFilterLabel: Record<CollectionStage, string> = {
  empty: '空素材组',
  'need-extract': '待生成图片',
  'need-screen': '待筛选',
  ready: '待标注',
  annotating: '标注中',
  done: '已完成',
  'all-rejected': '全被排除',
}

export const collectionStageColor: Record<CollectionStage, string> = {
  empty: 'default',
  'need-extract': 'gold',
  'need-screen': 'processing',
  ready: 'blue',
  annotating: 'purple',
  done: 'green',
  'all-rejected': 'red',
}

/** 页面上的流水线顺序；筛选按钮和每行的步骤条都按这个顺序排。 */
export const collectionStages: CollectionStage[] = [
  'empty',
  'need-extract',
  'need-screen',
  'ready',
  'annotating',
  'done',
  'all-rejected',
]

export function collectionKind(row: Pick<VideoCollectionOverview, 'asset_count' | 'video_count' | 'image_count'>): CollectionKind {
  if (!row.asset_count) return 'empty'
  if (row.video_count && row.image_count) return 'mixed'
  return row.video_count ? 'video' : 'image'
}

/**
 * 素材组在流水线上的位置。顺序固定：
 * 没有素材 → 还没生成图片 → 有待筛的图片 → 待标注 → 标注中 → 完成。
 */
export function collectionStage(row: VideoCollectionOverview): CollectionStage {
  if (!row.asset_count) return 'empty'
  if (!row.frame_batches || row.frame_total === 0) return 'need-extract'
  if (row.frame_candidate > 0) return 'need-screen'
  if (row.frame_selected === 0) return 'all-rejected'
  const started = row.annotation_annotated + row.annotation_reviewed
  if (row.annotation_reviewed >= row.frame_selected) return 'done'
  return started > 0 ? 'annotating' : 'ready'
}

export interface CollectionProgress {
  total: number
  selected: number
  excluded: number
  pending: number
  percent: number
}

/** 生成出来的图片里，已保留、已排除、还没筛的各有多少。 */
export function collectionProgress(row: VideoCollectionOverview): CollectionProgress {
  const total = Math.max(0, row.frame_total)
  const selected = Math.max(0, row.frame_selected)
  const excluded = Math.max(0, row.frame_rejected)
  const pending = Math.max(0, row.frame_candidate)
  return {
    total,
    selected,
    excluded,
    pending,
    percent: total ? Math.round((selected / total) * 100) : 0,
  }
}

export interface CollectionAnnotationProgress {
  total: number
  annotated: number
  reviewed: number
  pending: number
  percent: number
}

/** 保留下来的图片里，标注和审核到哪一步了。 */
export function collectionAnnotation(row: VideoCollectionOverview): CollectionAnnotationProgress {
  const total = Math.max(0, row.frame_selected)
  const annotated = Math.max(0, row.annotation_annotated)
  const reviewed = Math.max(0, row.annotation_reviewed)
  const done = annotated + reviewed
  return {
    total,
    annotated,
    reviewed,
    pending: Math.max(0, total - done),
    percent: total ? Math.round((Math.min(done, total) / total) * 100) : 0,
  }
}

export interface StageCell {
  key: 'upload' | 'frames' | 'screen' | 'annotate'
  label: string
  value: string
  state: 'done' | 'current' | 'todo'
}

/**
 * 每行卡片上的四步条：上传 → 生成图片 → 筛选 → 标注。
 * 数值本身就是进度，用户不用理解「抽帧批次」这类术语也能看出卡在哪。
 */
export function collectionStepRail(row: VideoCollectionOverview): StageCell[] {
  const stage = collectionStage(row)
  const screening = collectionProgress(row)
  const annotation = collectionAnnotation(row)

  const uploadState = row.asset_count > 0 ? 'done' : 'current'
  const framesState = row.asset_count === 0
    ? 'todo'
    : row.frame_total > 0
      ? 'done'
      : 'current'
  const screenState = row.frame_total === 0
    ? 'todo'
    : screening.pending > 0
      ? 'current'
      : 'done'
  let annotateState: StageCell['state']
  if (row.frame_selected === 0 || screening.pending > 0 || stage === 'all-rejected') annotateState = 'todo'
  else if (stage === 'done') annotateState = 'done'
  else annotateState = 'current'

  return [
    {
      key: 'upload',
      label: '上传素材',
      value: row.asset_count ? `${row.asset_count} 个文件` : '还没上传',
      state: uploadState,
    },
    {
      key: 'frames',
      label: '生成图片',
      value: row.frame_batches ? `${row.frame_total} 张` : '还没生成',
      state: framesState,
    },
    {
      key: 'screen',
      label: '筛选图片',
      value: row.frame_total ? `${screening.selected}/${screening.total} 保留` : '—',
      state: screenState,
    },
    {
      key: 'annotate',
      label: '标注图片',
      value: annotation.total ? `${Math.min(annotation.annotated + annotation.reviewed, annotation.total)}/${annotation.total} 完成` : '—',
      state: annotateState,
    },
  ]
}

export interface CollectionNextStep {
  label: string
  hint: string
  action: 'upload' | 'extract' | 'review' | 'annotate'
  search?: string
}

export function collectionNextStep(row: VideoCollectionOverview): CollectionNextStep {
  const stage = collectionStage(row)
  const annotation = collectionAnnotation(row)
  if (stage === 'empty') {
    return { label: '补充素材', hint: '这个素材组还没有任何视频或图片。', action: 'upload' }
  }
  if (stage === 'need-extract') {
    return {
      label: '生成图片',
      hint: row.frame_batches > 0 ? '图片可能正在生成，完成后自动刷新；长时间为 0 张可重新生成。' : '视频要按间隔截成图片，才能筛选和标注。',
      action: 'extract',
    }
  }
  if (stage === 'need-screen') {
    return {
      label: '去筛选图片',
      hint: `还有 ${row.frame_candidate} 张图片没决定去留。`,
      action: 'review',
      search: row.latest_batch_id ? reviewHandoffSearch(row.latest_batch_id) : undefined,
    }
  }
  if (stage === 'all-rejected') {
    return {
      label: '重新生成图片',
      hint: '上次生成的图片全部被排除了，换一个间隔再试。',
      action: 'extract',
    }
  }
  if (stage === 'done') {
    return {
      label: '查看标注',
      hint: `${annotation.total} 张图片已全部标注并审核。`,
      action: 'annotate',
    }
  }
  if (stage === 'annotating') {
    return {
      label: '继续标注',
      hint: `已处理 ${Math.min(annotation.annotated + annotation.reviewed, annotation.total)}/${annotation.total} 张。`,
      action: 'annotate',
    }
  }
  return {
    label: '开始标注',
    hint: `${annotation.total} 张图片已筛选好，进入时会自动同步。`,
    action: 'annotate',
  }
}

export function collectionTotals(rows: VideoCollectionOverview[]) {
  return rows.reduce(
    (totals, row) => {
      const stage = collectionStage(row)
      const annotation = collectionAnnotation(row)
      return {
        batches: totals.batches + 1,
        files: totals.files + row.asset_count,
        bytes: totals.bytes + row.total_size_bytes,
        frames: totals.frames + row.frame_total,
        selected: totals.selected + row.frame_selected,
        pending: totals.pending + row.frame_candidate,
        needExtract: totals.needExtract + (stage === 'need-extract' ? 1 : 0),
        needScreen: totals.needScreen + (stage === 'need-screen' ? 1 : 0),
        needAnnotate: totals.needAnnotate + (stage === 'ready' || stage === 'annotating' ? 1 : 0),
        done: totals.done + (stage === 'done' ? 1 : 0),
        annotated: totals.annotated + Math.min(annotation.annotated + annotation.reviewed, annotation.total),
      }
    },
    {
      batches: 0,
      files: 0,
      bytes: 0,
      frames: 0,
      selected: 0,
      pending: 0,
      needExtract: 0,
      needScreen: 0,
      needAnnotate: 0,
      done: 0,
      annotated: 0,
    },
  )
}

export function filterCollections(
  rows: VideoCollectionOverview[],
  filters: { query?: string; taskId?: string; stage?: StageFilter; taskNames?: Record<string, string> },
): VideoCollectionOverview[] {
  const query = (filters.query ?? '').trim().toLowerCase()
  const stage = filters.stage ?? 'all'
  return rows.filter((row) => {
    if (filters.taskId && row.task_id !== filters.taskId) return false
    if (stage !== 'all' && collectionStage(row) !== stage) return false
    if (!query) return true
    const haystack = [
      row.id,
      row.task_id,
      filters.taskNames?.[row.task_id] ?? '',
      ...row.asset_names,
    ].join(' ').toLowerCase()
    return haystack.includes(query)
  })
}

/** 自动生成的素材组标识：任务标识 + 时间，人能看到它属于谁、什么时候建的。 */
export function suggestCollectionId(taskId: string, now: Date = new Date()): string {
  const pad = (value: number) => String(value).padStart(2, '0')
  const stamp = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}`
  const safeTask = taskId.trim() || 'batch'
  return `${safeTask}-${stamp}`
}

export function suggestBatchId(now: Date = new Date()): string {
  const pad = (value: number) => String(value).padStart(2, '0')
  return `frames-${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`
}

/** 图片导入的批次标识，和图片 import 接口生成的 collection 前缀一致。 */
export function suggestImageBatchId(now: Date = new Date()): string {
  const pad = (value: number) => String(value).padStart(2, '0')
  return `images-${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`
}

/** 抽帧间隔换算成「1 分钟视频大约抽几张」，只用于让用户有量级概念。 */
export function intervalFrameHint(intervalSeconds: number): string {
  if (!Number.isFinite(intervalSeconds) || intervalSeconds <= 0) return ''
  const perMinute = Math.floor(60 / intervalSeconds)
  return `1 分钟视频约抽出 ${perMinute} 张图片`
}

export interface FrameExtractFormValues {
  interval?: number | null
  quality?: number | null
  startSeconds?: number | null
  endSeconds?: number | null
  maxFrames?: number | null
}

export const frameExtractDefaults = { interval: 1, quality: 95 } as const

/** Same rules the server enforces, so the dialog fails before a job starts. */
export function frameExtractValidationError(values: FrameExtractFormValues): string | null {
  const interval = values.interval
  if (interval == null || !Number.isFinite(interval) || interval <= 0) return '抽帧间隔要大于 0 秒'
  const quality = values.quality
  if (quality != null && (!Number.isFinite(quality) || quality < 1 || quality > 100)) return '画质要在 1–100 之间'
  const start = values.startSeconds
  const end = values.endSeconds
  if (start != null && start < 0) return '起始时间不能是负数'
  if (end != null && end <= (start ?? 0)) return '结束时间要晚于起始时间'
  const maxFrames = values.maxFrames
  if (maxFrames != null && (!Number.isInteger(maxFrames) || maxFrames < 1)) return '最多张数至少为 1'
  return null
}

/** 把表单值收敛成接口参数：空着的可选字段不传，而不是传 0。 */
export function frameExtractParams(values: FrameExtractFormValues) {
  const round = (value: number | null | undefined) =>
    value == null ? null : Math.round(value * 1000) / 1000
  return {
    interval: values.interval ?? frameExtractDefaults.interval,
    quality: values.quality ?? frameExtractDefaults.quality,
    startSeconds: round(values.startSeconds),
    endSeconds: round(values.endSeconds),
    maxFrames: values.maxFrames ?? null,
  }
}

function secondsLabel(seconds: number): string {
  return String(Math.round(Math.max(0, seconds) * 10) / 10)
}

function clockLabel(seconds: number): string {
  const total = Math.max(0, Math.round(seconds))
  const minutes = Math.floor(total / 60)
  return `${minutes}:${String(total % 60).padStart(2, '0')}`
}

function windowLabel(start: number, end: number): string {
  // Short windows read better in seconds; longer ones need m:ss.
  if (start < 60 && end < 60) return `${secondsLabel(start)}–${secondsLabel(end)} 秒`
  return `${clockLabel(start)}–${clockLabel(end)}`
}

/** 已经生成过的批次把当时的参数写出来，方便复现和判断重复。 */
export function batchExtractSummary(batch: {
  interval_seconds: number | null
  jpeg_quality: number | null
  start_seconds: number | null
  end_seconds: number | null
  max_frames: number | null
}): string {
  if (batch.interval_seconds == null) return ''
  const parts = [`每 ${batch.interval_seconds} 秒一张`]
  if (batch.start_seconds != null || batch.end_seconds != null) {
    const start = batch.start_seconds ?? 0
    const end = batch.end_seconds
    if (end == null) {
      parts.push(`从 ${start < 60 ? `${secondsLabel(start)} 秒` : clockLabel(start)}开始`)
    } else {
      parts.push(`区间 ${windowLabel(start, end)}`)
    }
  }
  if (batch.max_frames != null) parts.push(`最多 ${batch.max_frames} 张`)
  if (batch.jpeg_quality != null) parts.push(`画质 ${batch.jpeg_quality}`)
  return parts.join(' · ')
}

export function deleteCollectionWarning(row: VideoCollectionOverview): string {
  const parts = [
    row.asset_count ? `${row.asset_count} 个素材文件` : '',
    row.frame_batches ? `${row.frame_batches} 个图片批次（${row.frame_total} 张图片）` : '',
  ].filter(Boolean)
  return parts.length ? `该素材组包含 ${parts.join('、')}。` : '该素材组目前是空的。'
}
