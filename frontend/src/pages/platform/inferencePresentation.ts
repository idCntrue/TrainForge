import { parseServerTime } from '../../time'
import type { InferenceMode, TaskType } from '../../platform/types'

export interface InferenceModelOption {
  id: string
  task: TaskType
}

export function includeInferenceItemsForPreview(mode: InferenceMode): boolean {
  return mode !== 'mixed'
}

export function frameDetailsTitle(visible: number, total: number | null | undefined, paged: boolean): string {
  return paged ? `逐帧检出明细（当前页 ${visible} / 共 ${total ?? '—'} 帧）` : `逐帧检出明细（${visible} 帧）`
}

export function selectInitialInferenceModel(
  models: InferenceModelOption[],
  preferredTask: TaskType,
): { task: TaskType; modelId: string | undefined } {
  const selected = models.find((model) => model.task === preferredTask) ?? models[0]
  return {
    task: selected?.task ?? preferredTask,
    modelId: selected?.id,
  }
}

export function selectModelForTask(models: InferenceModelOption[], task: TaskType) {
  return models.find((model) => model.task === task)?.id
}

export function getInferencePreviewKind(
  mode: InferenceMode,
  mediaPath: string | undefined,
): 'image' | 'video' | 'none' {
  if (!mediaPath) return 'none'
  return mode === 'video' ? 'video' : 'image'
}

export function canInspectInferenceRawOutput(
  rawOutput?: { outputs: unknown[]; previewLimit: number },
  rawOutputError?: string,
) {
  return Boolean(rawOutput || rawOutputError)
}

export function clampInferenceResultIndex(index: number, resultCount: number) {
  if (resultCount <= 0) return 0
  return Math.min(Math.max(index, 0), resultCount - 1)
}

export function canNavigateInferenceResults(mode: InferenceMode, resultCount: number) {
  return mode === 'batch' && resultCount > 1
}

/** 推理状态不能复用训练页的文案：那里的 running 是「训练中」。 */
const inferenceStatusLabels: Record<string, string> = {
  queued: '排队中',
  running: '推理中',
  completed: '已完成',
  failed: '失败',
  cancelled: '已取消',
  interrupted: '已中断',
}

export function inferenceStatusLabel(status: string): string {
  return inferenceStatusLabels[status] ?? status
}

const inferenceModeLabels: Record<InferenceMode, string> = {
  image: '单张图片',
  batch: '批量图片',
  video: '视频',
  mixed: '混合',
}

export function inferenceModeLabel(mode: InferenceMode): string {
  return inferenceModeLabels[mode] ?? mode
}

const modelStatusLabels: Record<string, string> = {
  candidate: '候选',
  published: '已发布',
  blocked: '已阻断',
  archived: '已归档',
}

/** 推理页的模型下拉不要漏英文状态：中文界面里出现 "published" 很出戏。 */
export function inferenceModelStatusLabel(status: string): string {
  return modelStatusLabels[status] ?? status
}

export type HistoryStatusFilter = 'all' | 'active' | 'completed' | 'finished' | 'archived'

export function canSelectInference(status: string) { return status !== 'queued' && status !== 'running' }
export function inferenceActionText(action: 'archive' | 'unarchive' | 'delete', count: number) {
  if (action === 'archive') return `将 ${count} 条记录移入已归档，可随时恢复，输出文件保留。`
  if (action === 'unarchive') return `将 ${count} 条记录移回推理历史。`
  return `将永久删除 ${count} 条记录及其标注媒体、结果文件与上传原件，不可恢复。`
}
export function submitInferenceBatch<T>(client: { batchInferenceAction: (ids: string[], action: 'archive' | 'unarchive' | 'delete') => Promise<T> }, ids: string[], action: 'archive' | 'unarchive' | 'delete') {
  return client.batchInferenceAction(ids, action)
}

/** 历史筛选 → 后端的 status 参数（逗号分隔，空表示不过滤）。 */
export function historyStatusParam(filter: HistoryStatusFilter): string | undefined {
  if (filter === 'active') return 'queued,running'
  if (filter === 'completed') return 'completed'
  if (filter === 'finished') return 'failed,cancelled,interrupted'
  return undefined
}

/** 删掉当前页最后一条时回退一页，避免停在一个空页上。 */
export function pageAfterDelete(page: number, total: number, pageSize: number): number {
  const remaining = Math.max(0, total - 1)
  const lastPage = Math.max(1, Math.ceil(remaining / pageSize))
  return Math.min(Math.max(1, page), lastPage)
}

export function formatRunDuration(createdAt: string | null | undefined, finishedAt: string | null | undefined): string {
  if (!createdAt || !finishedAt) return '—'
  const start = parseServerTime(createdAt)
  const end = parseServerTime(finishedAt)
  if (!Number.isFinite(start) || !Number.isFinite(end) || end < start) return '—'
  const seconds = (end - start) / 1000
  if (seconds < 60) return `${seconds.toFixed(seconds < 10 ? 1 : 0)} 秒`
  const minutes = Math.floor(seconds / 60)
  return `${minutes} 分 ${Math.round(seconds % 60)} 秒`
}
