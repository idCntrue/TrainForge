import type { AnnotationShapeApiResponse, AnnotationTool } from '../../api'
import { formatClassLabel } from './classLabels'

const CLASS_COLORS = [
  '#d97706',
  '#2563eb',
  '#dc2626',
  '#7c3aed',
  '#0891b2',
  '#65a30d',
  '#db2777',
  '#475569',
]

export interface AnnotationObjectPresentation {
  id: string
  number: number
  color: string
  label: string
  shape: AnnotationShapeApiResponse
}

export function classColor(classId: number): string {
  const index = Math.abs(Math.trunc(classId)) % CLASS_COLORS.length
  return CLASS_COLORS[index]
}

export function buildObjectPresentation(
  shapes: AnnotationShapeApiResponse[],
  displayNames: Record<string, string> = {},
): AnnotationObjectPresentation[] {
  return shapes.map((shape, index) => ({
    id: shape.id,
    number: index + 1,
    color: classColor(shape.class_id),
    label: formatClassLabel(shape.class_name, displayNames),
    shape,
  }))
}

export function findCreatedShapeId(beforeIds: string[], afterIds: string[]): string | undefined {
  const previous = new Set(beforeIds)
  return afterIds.find((id) => !previous.has(id))
}

export function shapeVisualStyle(color: string, selected: boolean, draft = false) {
  const red = Number.parseInt(color.slice(1, 3), 16)
  const green = Number.parseInt(color.slice(3, 5), 16)
  const blue = Number.parseInt(color.slice(5, 7), 16)
  const fillAlpha = selected ? 0.2 : draft ? 0.06 : 0.12
  return {
    classStroke: color,
    fill: `rgba(${red},${green},${blue},${selected ? fillAlpha : fillAlpha})`,
    strokeWidth: selected ? 3 : draft ? 1.5 : 2,
    selectionStroke: selected ? '#34d399' : undefined,
    dash: draft ? [6, 4] : undefined,
  }
}

export function shapeLabelText(object: AnnotationObjectPresentation): string {
  const base = `#${object.number} ${object.label}`
  if (object.shape.status !== 'draft') return base
  const confidence = typeof object.shape.confidence === 'number' ? ` · ${Math.round(object.shape.confidence * 100)}%` : ''
  return `${base}${confidence} · 待确认`
}

const toolLabels: Record<Exclude<AnnotationTool, 'select'>, string> = {
  box: '新建矩形',
  polygon: '新建多边形',
  sam: 'SAM2 智能分割',
}

export function annotationModeLabel({
  tool,
  classLabel,
  readonly,
}: {
  tool: AnnotationTool
  classLabel: string
  readonly: boolean
}): string {
  if (readonly) return '已审核 · 只读'
  if (tool === 'select') return '选择模式 · 点击对象进行检查'
  return `${toolLabels[tool]} · 类别：${classLabel}`
}

/** 画布底部的一句话操作提示，告诉用户当前工具怎么用。 */
export function annotationToolHint({ tool, classLabel, readonly }: { tool: AnnotationTool; classLabel: string; readonly: boolean }): string {
  if (readonly) return '这张已审核，只能查看。要修改请点右侧「退回修改」。'
  const target = classLabel ? `当前类别：${classLabel}` : '请先在下方选择一个类别'
  if (tool === 'select') return '点击对象选中；拖动对象可移动，拖动多边形顶点可调整形状。'
  if (tool === 'box') return `在图片上拖拽画出矩形。${target}`
  if (tool === 'polygon') return `单击依次添加顶点，点回起点或双击闭合。${target}`
  return `点击目标添加区域，点击已选区域内部可排除。${target}`
}
