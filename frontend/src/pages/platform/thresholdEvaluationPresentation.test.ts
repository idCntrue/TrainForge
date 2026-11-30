import { describe, expect, it } from 'vitest'

import { thresholdComparison } from './thresholdEvaluationPresentation'

const point = (threshold: number, precision: number, recall: number, f1: number) => ({ threshold, precision, recall, f1 })

describe('thresholdComparison', () => {
  it('shows the same-condition gain over the product default', () => {
    const comparison = thresholdComparison(
      point(0.44, 0.9383, 0.8837, 0.9102),
      point(0.25, 0.8333, 0.9302, 0.8791),
    )
    expect(comparison?.headline).toBe('推荐阈值 0.440，F1 0.910')
    expect(comparison?.comparison).toBe('默认 0.25：F1 0.879 → 0.910（+0.031）')
    expect(comparison?.detail).toBe('同条件 precision +0.105，recall −0.046')
    expect(comparison?.tone).toBe('gain')
  })

  it('marks a recommendation that is worse than the default', () => {
    const comparison = thresholdComparison(
      point(0.6, 0.9, 0.7, 0.787),
      point(0.25, 0.85, 0.88, 0.865),
    )
    expect(comparison?.tone).toBe('loss')
    expect(comparison?.comparison).toContain('−0.078')
  })

  it('treats rounding-equal F1 as flat', () => {
    const comparison = thresholdComparison(
      point(0.3, 0.9, 0.9, 0.9),
      point(0.25, 0.9, 0.9, 0.9),
    )
    expect(comparison?.tone).toBe('flat')
  })

  it('explains a missing baseline instead of inventing numbers', () => {
    const comparison = thresholdComparison(point(0.42, 1, 1, 1), null)
    expect(comparison?.comparison).toBe('曲线在 0.25 处没有数据点，无法同条件对比。')
    expect(comparison?.detail).toBe('')
  })

  it('returns null without a best point', () => {
    expect(thresholdComparison(null, point(0.25, 1, 1, 1))).toBeNull()
  })
})
