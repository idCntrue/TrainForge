import { parseServerTime } from '../../time'
import type { TaskClassExample, TaskClassExampleShape } from '../../api'

export const MAX_CLASS_EXAMPLES = 3
export const MAX_CAPTION_LENGTH = 200
export const MAX_EXAMPLE_FILE_BYTES = 5 * 1024 * 1024
export const EXAMPLE_IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.webp']

export interface NormalizedRect {
  x: number
  y: number
  width: number
  height: number
}

export function clampUnit(value: number): number {
  if (!Number.isFinite(value)) return 0
  return Math.min(1, Math.max(0, value))
}

/** Convert a pointer position to normalized image coordinates (0..1). */
export function normalizedPointFromClient(
  clientX: number,
  clientY: number,
  rect: { left: number; top: number; width: number; height: number },
): [number, number] {
  if (!rect.width || !rect.height) return [0, 0]
  const x = clampUnit((clientX - rect.left) / rect.width)
  const y = clampUnit((clientY - rect.top) / rect.height)
  return [Math.round(x * 1e6) / 1e6, Math.round(y * 1e6) / 1e6]
}

export function normalizedBoxFromPoints(start: [number, number], end: [number, number]): number[] {
  const x1 = Math.round(Math.min(start[0], end[0]) * 1e6) / 1e6
  const y1 = Math.round(Math.min(start[1], end[1]) * 1e6) / 1e6
  const x2 = Math.round(Math.max(start[0], end[0]) * 1e6) / 1e6
  const y2 = Math.round(Math.max(start[1], end[1]) * 1e6) / 1e6
  return [x1, y1, x2, y2]
}

/**
 * Drop consecutive near-duplicate vertices (double click adds a second point
 * in the same spot) and a closing vertex that repeats the first one.
 */
export function cleanPolygonPoints(points: number[], epsilon = 0.02): number[] {
  const cleaned: number[] = []
  for (let index = 0; index + 1 < points.length; index += 2) {
    const x = points[index]
    const y = points[index + 1]
    if (cleaned.length >= 2) {
      const lastX = cleaned[cleaned.length - 2]
      const lastY = cleaned[cleaned.length - 1]
      if (Math.hypot(x - lastX, y - lastY) < epsilon) continue
    }
    cleaned.push(x, y)
  }
  if (cleaned.length >= 4) {
    const firstX = cleaned[0]
    const firstY = cleaned[1]
    const lastX = cleaned[cleaned.length - 2]
    const lastY = cleaned[cleaned.length - 1]
    if (Math.hypot(firstX - lastX, firstY - lastY) < epsilon) cleaned.splice(cleaned.length - 2, 2)
  }
  return cleaned
}

export function boxRect(points: number[]): NormalizedRect {
  const x1 = clampUnit(points[0] ?? 0)
  const y1 = clampUnit(points[1] ?? 0)
  const x2 = clampUnit(points[2] ?? 0)
  const y2 = clampUnit(points[3] ?? 0)
  return { x: Math.min(x1, x2), y: Math.min(y1, y2), width: Math.abs(x2 - x1), height: Math.abs(y2 - y1) }
}

export function polygonAttribute(points: number[]): string {
  const pairs: string[] = []
  for (let index = 0; index + 1 < points.length; index += 2) {
    pairs.push(`${points[index]},${points[index + 1]}`)
  }
  return pairs.join(' ')
}

export function pointsToSvgPoints(points: number[]): string {
  return polygonAttribute(points)
}

/** Client-side gate that mirrors the server rules before a round trip. */
export function validateExampleDraft(input: {
  shapes: TaskClassExampleShape[]
  taskType: 'detect' | 'segment'
  hasImage: boolean
  caption: string
}): string | undefined {
  if (!input.hasImage) return '请先选择一张示例图片'
  if (!input.shapes.length) return '请先在示例图上画出要标注的物体'
  if (input.caption.length > MAX_CAPTION_LENGTH) return `说明文字不能超过 ${MAX_CAPTION_LENGTH} 字`
  for (const shape of input.shapes) {
    if (shape.shape_type !== (input.taskType === 'detect' ? 'box' : 'polygon')) {
      return input.taskType === 'detect' ? '检测任务只能画矩形框' : '分割任务只能画多边形'
    }
    if (shape.points.some((value) => !Number.isFinite(value) || value < 0 || value > 1)) return '轮廓坐标必须在图片范围内'
    if (shape.shape_type === 'box') {
      const rect = boxRect(shape.points)
      if (shape.points.length !== 4 || rect.width <= 0 || rect.height <= 0) return '矩形框太小，请重新画'
    } else if (shape.points.length < 6 || shape.points.length % 2 !== 0) {
      return '多边形至少需要 3 个点'
    }
  }
  return undefined
}

export function validateExampleFile(file: File): string | undefined {
  const name = file.name.toLowerCase()
  if (!EXAMPLE_IMAGE_EXTENSIONS.some((extension) => name.endsWith(extension))) return '仅支持 JPG、PNG、WebP 图片'
  if (!file.size) return '图片文件是空的'
  if (file.size > MAX_EXAMPLE_FILE_BYTES) return '示例图片不能超过 5 MB'
  return undefined
}

export function groupExamplesByClass(examples: TaskClassExample[]): Record<string, TaskClassExample[]> {
  const grouped: Record<string, TaskClassExample[]> = {}
  for (const example of examples) {
    const list = grouped[example.class_key] ?? (grouped[example.class_key] = [])
    list.push(example)
  }
  for (const list of Object.values(grouped)) {
    list.sort((a, b) => a.sort_order - b.sort_order || parseServerTime(a.created_at) - parseServerTime(b.created_at))
  }
  return grouped
}

export function exampleShapeSummary(shape: TaskClassExampleShape): string {
  return shape.shape_type === 'box' ? '矩形' : '多边形'
}
