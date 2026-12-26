import type { TrainingWeightMapping } from '../../../api'

export type WeightMode = 'official' | 'history' | 'upload'
export function weightMappingKey(release: string, classes: string[], aliases: Record<string, string>, mode: WeightMode, ref: string, file: File | null): string {
  return JSON.stringify([release, classes, aliases, mode, ref, file ? [file.name, file.size, file.lastModified] : null])
}
export function weightMappingError(mode: WeightMode, ref: string, file: File | null, mapping: TrainingWeightMapping | undefined, confirmed: boolean, checkedKey: string, currentKey: string): string | null {
  if (mode === 'official') return null
  if (mode === 'history' && !ref) return '请选择历史权重'
  if (mode === 'upload' && !file) return '请选择一个 .pt 权重文件'
  if (!mapping || checkedKey !== currentKey) return '请等待类别映射检查完成'
  if (mapping.status === 'blocked') return '该权重不可用于本次训练'
  if (mapping.status !== 'compatible' && !confirmed) return '请先确认类别映射'
  if (mapping.requires_confirmation && !confirmed) return '请先确认类别映射'
  return null
}
