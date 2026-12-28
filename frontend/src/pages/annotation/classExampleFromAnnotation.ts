import type { AnnotationImageApiResponse, AnnotationShapeApiResponse, TaskClassExample } from '../../api'

export function exampleDisabledReason(image: AnnotationImageApiResponse): string | undefined {
  if (image.status !== 'reviewed') return '审核通过后可设为示例图'
  if (!image.shapes.some((shape) => shape.status === 'confirmed' && image.classes.includes(shape.class_name))) return '暂无已确认标注'
  return undefined
}

export function confirmedShapesByClass(image: AnnotationImageApiResponse): Record<string, AnnotationShapeApiResponse[]> {
  const result: Record<string, AnnotationShapeApiResponse[]> = {}
  for (const shape of image.shapes) {
    if (shape.status !== 'confirmed' || !image.classes.includes(shape.class_name)) continue
    ;(result[shape.class_name] ??= []).push(shape)
  }
  return result
}

export function exampleCount(examples: TaskClassExample[], classKey: string): number {
  return examples.filter((item) => item.class_key === classKey).length
}

export function shapeIdsForClass(groups: Record<string, AnnotationShapeApiResponse[]>, classKey: string): string[] {
  return (groups[classKey] ?? []).map((shape) => shape.id)
}

export function canSaveAnnotationExample(input: { loading: boolean; loadFailed: boolean; classKey: string; shapeIds: string[]; caption: string; count: number }): boolean {
  return !input.loading && !input.loadFailed && !!input.classKey && input.shapeIds.length > 0 && !!input.caption.trim() && input.count < 3
}

export async function saveAnnotationExample(
  create: () => Promise<TaskClassExample>, onSaved: (example: TaskClassExample) => void,
): Promise<string | undefined> {
  try {
    const example = await create()
    onSaved(example)
    return undefined
  } catch (error) {
    return error instanceof Error ? error.message : '保存示例图失败'
  }
}
