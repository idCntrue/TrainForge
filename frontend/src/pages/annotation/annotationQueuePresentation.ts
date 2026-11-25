import type { AnnotationImageSummaryApiResponse, AnnotationStatus } from '../../api'

export const annotationStatusLabels: Record<AnnotationStatus, string> = {
  pending: '待标注',
  annotated: '待审核',
  reviewed: '已审核',
}

type FrameReference = Pick<AnnotationImageSummaryApiResponse, 'frame_id' | 'source_name' | 'frame_index' | 'timestamp_ms'>

/** 0:12 / 12:05 / 1:02:03 */
export function formatFrameTimestamp(milliseconds?: number | null): string {
  if (milliseconds == null || !Number.isFinite(milliseconds) || milliseconds < 0) return ''
  const totalSeconds = Math.floor(milliseconds / 1000)
  const hours = Math.floor(totalSeconds / 3600)
  const minutes = Math.floor((totalSeconds % 3600) / 60)
  const seconds = totalSeconds % 60
  const pad = (value: number) => String(value).padStart(2, '0')
  return hours > 0 ? `${hours}:${pad(minutes)}:${pad(seconds)}` : `${minutes}:${pad(seconds)}`
}

function withoutExtension(name: string): string {
  return name.replace(/\.[^.]+$/, '')
}

/** 生产环境 frame_id 是 32 位 hash，直接展示没有意义；没有来源名时给一个短标识兜底。 */
export function shortFrameId(frameId: string): string {
  const tail = frameId.replace(/^frame-/, '')
  if (tail.length <= 10) return tail || frameId
  return `…${tail.slice(-8)}`
}

export function queueItemLabel(item: FrameReference): string {
  const source = item.source_name?.trim()
  if (source) return withoutExtension(source)
  return `图片 ${shortFrameId(item.frame_id)}`
}

export function queueItemMeta(item: FrameReference): string {
  const parts: string[] = []
  if (item.frame_index != null && item.frame_index >= 0) parts.push(`第 ${item.frame_index + 1} 帧`)
  const time = formatFrameTimestamp(item.timestamp_ms)
  if (time.length > 0) parts.push(time)
  return parts.join(' · ')
}

export function queueItemNumber(page: number, pageSize: number, index: number): number {
  return (page - 1) * pageSize + index + 1
}

export function imageContextTitle(image: FrameReference): string {
  return queueItemLabel(image)
}

export function imageContextMeta(image: FrameReference & { width: number; height: number }): string {
  const parts = [queueItemMeta(image), `${image.width} × ${image.height}`].filter((part) => part.length > 0)
  return parts.join(' · ')
}
