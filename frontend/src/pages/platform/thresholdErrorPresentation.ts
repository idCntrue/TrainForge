import type { EvaluationErrorImage } from '../../api'

export type ErrorFilter = 'all' | 'missing' | 'false_positive' | 'wrong_class'

export const ERROR_FILTER_OPTIONS: Array<{ value: ErrorFilter; label: string }> = [
  { value: 'all', label: '全部' },
  { value: 'missing', label: '漏检' },
  { value: 'false_positive', label: '误检' },
  { value: 'wrong_class', label: '类别错' },
]

/** One image can match several categories; each filter is an "any" check. */
export function matchesErrorFilter(image: EvaluationErrorImage, filter: ErrorFilter): boolean {
  if (filter === 'missing') return image.false_negative > 0
  if (filter === 'false_positive') return image.false_positive > 0
  if (filter === 'wrong_class') return image.wrong_class > 0
  return true
}

/** Why this error image has no 去标注 button, in the operator's words. */
export function errorJumpNote(image: EvaluationErrorImage, hasTask: boolean): string {
  if (!image.frame_id) return '该版本未记录帧 ID，无法跳转'
  if (image.frame_available === false) return '该帧已不在标注队列，无法跳转'
  if (!hasTask) return '缺少任务信息，无法跳转'
  return ''
}
