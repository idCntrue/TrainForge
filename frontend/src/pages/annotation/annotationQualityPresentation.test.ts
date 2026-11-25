import { describe, expect, it } from 'vitest'

import type { AnnotationQualityIssueApiResponse, AnnotationQualityReportApiResponse } from '../../api'
import {
  annotationQualityRuleLabel,
  groupQualityIssues,
  qualityIssueCountsText,
  qualityIssueObjectText,
  summarizeQualityReport,
} from './annotationQualityPresentation'

function issue(overrides: Partial<AnnotationQualityIssueApiResponse>): AnnotationQualityIssueApiResponse {
  return {
    code: 'tiny_shape',
    severity: 'warning',
    frame_id: 'frame-1',
    message: '目标只占画面 0.010%',
    ...overrides,
  }
}

function report(overrides: Partial<AnnotationQualityReportApiResponse>): AnnotationQualityReportApiResponse {
  return {
    task_id: 'inspection',
    scanned_images: 3,
    scanned_shapes: 12,
    images_with_issues: 0,
    error_count: 0,
    warning_count: 0,
    code_counts: {},
    issues: [],
    truncated: false,
    ...overrides,
  }
}

describe('annotation quality presentation', () => {
  it('maps known rules to Chinese labels and falls back to the raw code', () => {
    expect(annotationQualityRuleLabel('duplicate_box')).toBe('重复框')
    expect(annotationQualityRuleLabel('future_rule')).toBe('future_rule')
  })

  it('groups by frame, keeps frame order and puts errors first inside a frame', () => {
    const groups = groupQualityIssues([
      issue({ frame_id: 'frame-a', frame_index: 0, source_name: 'clip.mp4', code: 'tiny_shape' }),
      issue({ frame_id: 'frame-b', frame_index: 4, code: 'duplicate_box', severity: 'error' }),
      issue({ frame_id: 'frame-a', frame_index: 0, source_name: 'clip.mp4', code: 'duplicate_box', severity: 'error' }),
    ])

    expect(groups.map((group) => group.frameId)).toEqual(['frame-a', 'frame-b'])
    expect(groups[0].label).toBe('clip')
    expect(groups[0].meta).toBe('第 1 帧')
    expect(groups[0].issues.map((item) => item.code)).toEqual(['duplicate_box', 'tiny_shape'])
    expect(groups[1].issues).toHaveLength(1)
  })

  it('describes object numbers in duplicate issues', () => {
    expect(qualityIssueObjectText(issue({ object_number: 2 }))).toBe('对象 #2')
    expect(qualityIssueObjectText(issue({ object_number: 2, related_object_number: 5 }))).toBe('对象 #2 与 #5')
    expect(qualityIssueObjectText(issue({}))).toBe('')
  })

  it('summarizes a clean report', () => {
    const summary = summarizeQualityReport(report({}))
    expect(summary.tone).toBe('clean')
    expect(summary.title).toBe('没有发现标注问题')
    expect(summary.description).toContain('扫描 3 张图片、12 个对象')
  })

  it('summarizes errors, warnings and truncation', () => {
    const summary = summarizeQualityReport(report({ images_with_issues: 2, error_count: 1, warning_count: 4, truncated: true }))
    expect(summary.tone).toBe('error')
    expect(summary.title).toBe('2 张图片有 5 个问题')
    expect(summary.description).toContain('1 个必须修复')
    expect(summary.description).toContain('4 个建议检查')
    expect(summary.description).toContain('500 条上限')
  })

  it('orders the code counts line by rule order', () => {
    expect(qualityIssueCountsText({ tiny_shape: 2, duplicate_box: 1, huge_shape: 0 })).toBe('重复框 1 · 极小目标 2')
  })
})
