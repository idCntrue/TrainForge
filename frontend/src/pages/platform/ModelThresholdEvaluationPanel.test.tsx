import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'

import type { ThresholdRecommendationApiResponse } from '../../api'
import { ModelThresholdEvaluationPanel } from './ModelThresholdEvaluationPanel'

const available: ThresholdRecommendationApiResponse = {
  available: true,
  evaluation_id: 'evaluation-1',
  split: 'val',
  generated_at: '2026-11-30T03:14:27Z',
  default_confidence: 0.25,
  best: { threshold: 0.44, precision: 0.9383, recall: 0.8837, f1: 0.9102 },
  baseline: { threshold: 0.25, precision: 0.8333, recall: 0.9302, f1: 0.8791 },
  per_class: [],
}

describe('ModelThresholdEvaluationPanel', () => {
  it('shows the recommendation against the default threshold', () => {
    const html = renderToStaticMarkup(<ModelThresholdEvaluationPanel recommendation={available} loading={false} />)

    expect(html).toContain('置信度评估')
    expect(html).toContain('val 划分')
    expect(html).toContain('推荐阈值 0.440，F1 0.910')
    expect(html).toContain('默认 0.25：F1 0.879 → 0.910（+0.031）')
    expect(html).not.toContain('暂不建议切换')
  })

  it('renders nothing while loading or without a completed evaluation', () => {
    expect(renderToStaticMarkup(<ModelThresholdEvaluationPanel loading recommendation={available} />)).toBe('')
    expect(renderToStaticMarkup(<ModelThresholdEvaluationPanel loading={false} recommendation={{ available: false, reason: '尚未运行' }} />)).toBe('')
    expect(renderToStaticMarkup(<ModelThresholdEvaluationPanel loading={false} />)).toBe('')
  })

  it('warns when the recommendation is worse than the default', () => {
    const html = renderToStaticMarkup(<ModelThresholdEvaluationPanel loading={false} recommendation={{
      ...available,
      best: { threshold: 0.6, precision: 0.9, recall: 0.7, f1: 0.787 },
      baseline: { threshold: 0.25, precision: 0.85, recall: 0.88, f1: 0.865 },
    }} />)
    expect(html).toContain('暂不建议切换')
  })
})
