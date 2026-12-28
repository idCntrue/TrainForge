import { formatBeijingDateTime } from '../../time'
import { Tag } from 'antd'

import type { ThresholdRecommendationApiResponse } from '../../api'
import { thresholdComparison } from './thresholdEvaluationPresentation'

/**
 * Model-card block: the latest threshold recommendation next to the same
 * split's curve at the product default.  Rendered only when a completed
 * threshold evaluation exists, so models without one stay uncluttered.
 */
export function ModelThresholdEvaluationPanel({
  recommendation,
  loading,
}: {
  recommendation?: ThresholdRecommendationApiResponse
  loading: boolean
}) {
  if (loading || !recommendation?.available) return null
  const comparison = thresholdComparison(
    recommendation.best,
    recommendation.baseline,
    recommendation.default_confidence ?? 0.25,
  )
  if (!comparison) return null
  const generated = recommendation.generated_at
    ? formatBeijingDateTime(recommendation.generated_at)
    : ''
  return <section className="model-threshold-panel" aria-label="模型置信度评估">
    <div className="model-threshold-heading">
      <strong>置信度评估</strong>
      <span>{recommendation.split ? `${recommendation.split} 划分` : '验证集'}{generated ? ` · ${generated}` : ''}</span>
      <Tag color={comparison.tone === 'gain' ? 'green' : comparison.tone === 'loss' ? 'red' : 'default'}>同条件对比</Tag>
    </div>
    <p className="model-threshold-headline">{comparison.headline}</p>
    <p className="model-threshold-comparison">{comparison.comparison}</p>
    {comparison.detail && <small className="model-threshold-detail">{comparison.detail}</small>}
    {comparison.tone === 'loss' && <p className="model-threshold-warning">推荐值在同一份数据上不如默认阈值，暂不建议切换；请先检查评估口径。</p>}
  </section>
}
