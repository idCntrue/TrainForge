import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it, vi } from 'vitest'

import type { AnnotationQualityReportApiResponse } from '../../api'
import { AnnotationQualityPanel } from './AnnotationQualityPanel'

const report: AnnotationQualityReportApiResponse = {
  task_id: 'inspection',
  scanned_images: 2,
  scanned_shapes: 5,
  images_with_issues: 1,
  error_count: 1,
  warning_count: 0,
  code_counts: { duplicate_box: 1 },
  issues: [{
    code: 'duplicate_box',
    severity: 'error',
    frame_id: 'frame-1',
    message: '对象 #1 与 #2 几乎完全重合（IoU 1.00），可能重复标注',
    shape_id: 'shape-1',
    related_shape_id: 'shape-2',
    class_name: 'door',
    object_number: 1,
    related_object_number: 2,
    source_name: 'clip.mp4',
    frame_index: 3,
  }],
  truncated: false,
}

describe('AnnotationQualityPanel', () => {
  it('renders the summary, code counts and each issue', () => {
    const html = renderToStaticMarkup(<AnnotationQualityPanel
      report={report}
      loading={false}
      error=""
      onRetry={vi.fn()}
      onSelectIssue={vi.fn()}
    />)

    expect(html).toContain('1 张图片有 1 个问题')
    expect(html).toContain('重复框 1')
    expect(html).toContain('clip')
    expect(html).toContain('第 4 帧')
    expect(html).toContain('对象 #1 与 #2')
    expect(html).toContain('不会修改任何数据')
  })

  it('shows the empty state when the task is clean', () => {
    const html = renderToStaticMarkup(<AnnotationQualityPanel
      report={{ ...report, images_with_issues: 0, error_count: 0, code_counts: {}, issues: [] }}
      loading={false}
      error=""
      onRetry={vi.fn()}
      onSelectIssue={vi.fn()}
    />)

    expect(html).toContain('没有发现标注问题')
    expect(html).toContain('没有需要处理的标注')
  })

  it('shows an error with a retry action', () => {
    const html = renderToStaticMarkup(<AnnotationQualityPanel
      loading={false}
      error="任务不存在"
      onRetry={vi.fn()}
      onSelectIssue={vi.fn()}
    />)

    expect(html).toContain('质检失败')
    expect(html).toContain('任务不存在')
    expect(html).toContain('重试')
  })
})
