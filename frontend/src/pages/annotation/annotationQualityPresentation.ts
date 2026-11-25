import type { AnnotationQualityIssueApiResponse, AnnotationQualityReportApiResponse } from '../../api'
import { queueItemLabel, queueItemMeta } from './annotationQueuePresentation'

export const annotationQualityRuleLabels: Record<string, string> = {
  duplicate_box: '重复框',
  cross_class_overlap: '跨类重合',
  tiny_shape: '极小目标',
  huge_shape: '超大目标',
  out_of_bounds: '越界框',
  degenerate_box: '无效框',
  invalid_shape: '无效标注',
  low_confidence_draft: '低置信草稿',
}

export const annotationQualityRuleHints: Record<string, string> = {
  duplicate_box: '同类两个框几乎完全重合',
  cross_class_overlap: '同一目标被标成两个类别',
  tiny_shape: '目标面积过小，可能是误点',
  huge_shape: '目标几乎占满画面，可能是整图框',
  out_of_bounds: '框超出画面边界',
  degenerate_box: '框宽或高为 0，导出时会被丢弃',
  invalid_shape: '坐标损坏或点数不足',
  low_confidence_draft: '模型草稿置信度低于 0.50 且尚未确认',
}

export const annotationQualityRuleOrder = Object.keys(annotationQualityRuleLabels)

export function annotationQualityRuleLabel(code: string): string {
  return annotationQualityRuleLabels[code] ?? code
}

export function annotationQualityRuleHint(code: string): string {
  return annotationQualityRuleHints[code] ?? ''
}

export interface AnnotationQualityIssueGroup {
  frameId: string
  label: string
  meta: string
  issues: AnnotationQualityIssueApiResponse[]
}

function severityRank(issue: AnnotationQualityIssueApiResponse): number {
  return issue.severity === 'error' ? 0 : 1
}

export function sortQualityIssues(issues: AnnotationQualityIssueApiResponse[]): AnnotationQualityIssueApiResponse[] {
  return [...issues].sort((left, right) => severityRank(left) - severityRank(right))
}

/** Groups issues by image while keeping the server's frame order, so review moves image by image. */
export function groupQualityIssues(issues: AnnotationQualityIssueApiResponse[]): AnnotationQualityIssueGroup[] {
  const groups = new Map<string, AnnotationQualityIssueGroup>()
  for (const issue of issues) {
    let group = groups.get(issue.frame_id)
    if (!group) {
      const reference = { frame_id: issue.frame_id, source_name: issue.source_name, frame_index: issue.frame_index, timestamp_ms: null }
      group = { frameId: issue.frame_id, label: queueItemLabel(reference), meta: queueItemMeta(reference), issues: [] }
      groups.set(issue.frame_id, group)
    }
    group.issues.push(issue)
  }
  return [...groups.values()].map((group) => ({ ...group, issues: sortQualityIssues(group.issues) }))
}

export function qualityIssueObjectText(issue: AnnotationQualityIssueApiResponse): string {
  if (issue.object_number == null) return ''
  if (issue.related_object_number != null) return `对象 #${issue.object_number} 与 #${issue.related_object_number}`
  return `对象 #${issue.object_number}`
}

export interface QualityReportSummary {
  tone: 'clean' | 'warning' | 'error'
  title: string
  description: string
}

export function summarizeQualityReport(report: AnnotationQualityReportApiResponse): QualityReportSummary {
  const scope = `扫描 ${report.scanned_images} 张图片、${report.scanned_shapes} 个对象`
  if (report.error_count === 0 && report.warning_count === 0) {
    return { tone: 'clean', title: '没有发现标注问题', description: `${scope}，未发现重复框、越界框或低置信草稿。` }
  }
  const parts: string[] = []
  if (report.error_count > 0) parts.push(`${report.error_count} 个必须修复`)
  if (report.warning_count > 0) parts.push(`${report.warning_count} 个建议检查`)
  const truncated = report.truncated ? '；结果已达到 500 条上限，修复后重新运行可查看更多' : ''
  return {
    tone: report.error_count > 0 ? 'error' : 'warning',
    title: `${report.images_with_issues} 张图片有 ${report.error_count + report.warning_count} 个问题`,
    description: `${scope}：${parts.join('、')}${truncated}。`,
  }
}

export function qualityIssueCountsText(counts: Record<string, number>): string {
  const entries = Object.entries(counts)
    .filter(([, count]) => count > 0)
    .sort((left, right) => annotationQualityRuleOrder.indexOf(left[0]) - annotationQualityRuleOrder.indexOf(right[0]))
  return entries.map(([code, count]) => `${annotationQualityRuleLabel(code)} ${count}`).join(' · ')
}
