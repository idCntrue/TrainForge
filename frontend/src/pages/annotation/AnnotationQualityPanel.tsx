import { Alert, Button, Empty, Spin, Tag } from 'antd'
import { ArrowRight, RefreshCw } from 'lucide-react'

import type { AnnotationQualityIssueApiResponse, AnnotationQualityReportApiResponse } from '../../api'
import {
  annotationQualityRuleHint,
  annotationQualityRuleLabel,
  groupQualityIssues,
  qualityIssueCountsText,
  qualityIssueObjectText,
  summarizeQualityReport,
} from './annotationQualityPresentation'

export interface AnnotationQualityPanelProps {
  report?: AnnotationQualityReportApiResponse
  loading: boolean
  error: string
  onRetry: () => void
  onSelectIssue: (issue: AnnotationQualityIssueApiResponse) => void
}

export function AnnotationQualityPanel({ report, loading, error, onRetry, onSelectIssue }: AnnotationQualityPanelProps) {
  if (error) {
    return <Alert
      type="error"
      showIcon
      message="质检失败"
      description={error}
      action={<Button size="small" icon={<RefreshCw size={14} />} onClick={onRetry}>重试</Button>}
    />
  }
  if (loading && !report) {
    return <div className="annotation-quality-loading"><Spin tip="正在扫描标注…" /></div>
  }
  if (!report) {
    return <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="选择任务后运行质检" />
  }

  const summary = summarizeQualityReport(report)
  const groups = groupQualityIssues(report.issues)
  const countsText = qualityIssueCountsText(report.code_counts)

  return <div className="annotation-quality-panel">
    <Alert type={summary.tone === 'clean' ? 'success' : summary.tone} showIcon message={summary.title} description={summary.description} />
    {countsText && <p className="annotation-quality-counts">{countsText}</p>}
    {groups.length === 0
      ? <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="这张任务下没有需要处理的标注" />
      : groups.map((group) => <section className="annotation-quality-group" key={group.frameId}>
        <header>
          <strong title={group.label}>{group.label}</strong>
          <span>{group.meta ? `${group.meta} · ` : ''}{group.issues.length} 个问题</span>
        </header>
        {group.issues.map((issue, index) => <button
          type="button"
          key={`${issue.code}-${issue.shape_id ?? 'frame'}-${issue.related_shape_id ?? index}`}
          className={`annotation-quality-issue ${issue.severity}`}
          onClick={() => onSelectIssue(issue)}
        >
          <Tag color={issue.severity === 'error' ? 'red' : 'orange'}>{annotationQualityRuleLabel(issue.code)}</Tag>
          <span className="annotation-quality-issue-body">
            <em>{issue.message}</em>
            <span>{[qualityIssueObjectText(issue), annotationQualityRuleHint(issue.code)].filter(Boolean).join(' · ')}</span>
          </span>
          <ArrowRight size={14} />
        </button>)}
      </section>)}
    <p className="annotation-quality-footnote">质检只读取标注，不会修改任何数据。点击问题可定位到对应图片和对象。</p>
  </div>
}
