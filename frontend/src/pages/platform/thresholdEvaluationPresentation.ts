import type { ThresholdPoint } from '../../api'

export interface ThresholdComparison {
  /** 推荐阈值与它自己的 F1，一句话结论。 */
  headline: string
  /** 推荐值 vs 产品默认值的同条件对比。 */
  comparison: string
  /** precision / recall 的变化，避免只看 F1 掩盖召回下降。 */
  detail: string
  tone: 'gain' | 'loss' | 'flat'
}

const round = (value: number) => value.toFixed(3)

const signed = (value: number) => `${value >= 0 ? '+' : '−'}${Math.abs(value).toFixed(3)}`

export function thresholdComparison(
  best?: ThresholdPoint | null,
  baseline?: ThresholdPoint | null,
  defaultConfidence = 0.25,
): ThresholdComparison | null {
  if (!best || !Number.isFinite(best.threshold)) return null
  const headline = `推荐阈值 ${round(best.threshold)}，F1 ${round(best.f1)}`
  if (!baseline) {
    return {
      headline,
      comparison: `曲线在 ${defaultConfidence} 处没有数据点，无法同条件对比。`,
      detail: '',
      tone: 'flat',
    }
  }
  const delta = best.f1 - baseline.f1
  const tone = delta > 0.0005 ? 'gain' : delta < -0.0005 ? 'loss' : 'flat'
  return {
    headline,
    comparison: `默认 ${defaultConfidence}：F1 ${round(baseline.f1)} → ${round(best.f1)}（${signed(delta)}）`,
    detail: `同条件 precision ${signed(best.precision - baseline.precision)}，recall ${signed(best.recall - baseline.recall)}`,
    tone,
  }
}
