import type { AiConnection, AiFrameReviewApiResponse, AiModelEntry } from '../../api'

const findingKindLabels: Record<string, string> = {
  missing: '漏标',
  wrong_class: '类别错',
  duplicate: '重复框',
  loose_box: '框不贴',
}

export function findingKindLabel(kind: string): string {
  return findingKindLabels[kind] ?? kind
}

export interface ReviewVerdictPresentation {
  label: string
  tone: 'success' | 'warning' | 'default'
  detail: string
}

export function reviewVerdictPresentation(review: AiFrameReviewApiResponse | null | undefined): ReviewVerdictPresentation {
  if (!review) return { label: '还没复核', tone: 'default', detail: '点「开始复核」让模型检查当前标注' }
  if (review.verdict === 'ok') return { label: '未发现明显问题', tone: 'success', detail: review.summary || '模型没有指出问题' }
  const count = review.findings.length
  return {
    label: '存疑',
    tone: 'warning',
    detail: review.summary || (count ? `模型指出 ${count} 处问题` : '模型认为有问题但没有给出细节'),
  }
}

/** Vision-capable models first; the saved default (if any) still wins for selection. */
export function reviewModelOptions(connection: AiConnection | undefined): AiModelEntry[] {
  if (!connection) return []
  return [...connection.models].sort((left, right) => {
    if (left.vision !== right.vision) return left.vision ? -1 : 1
    return left.id.localeCompare(right.id)
  })
}

export function initialReviewModel(connection: AiConnection | undefined): string | undefined {
  if (!connection) return undefined
  if (connection.default_model && connection.models.some((model) => model.id === connection.default_model)) {
    return connection.default_model
  }
  const options = reviewModelOptions(connection)
  return (options.find((model) => model.vision) ?? options[0])?.id
}

export function reasoningLevelOptions(model: AiModelEntry | undefined): Array<{ value: string; label: string }> {
  const reasoning = model?.reasoning
  if (!reasoning || reasoning.mode === 'none' || !reasoning.levels.length) return []
  return reasoning.levels.map((level) => ({
    value: level,
    label: reasoning.default === level ? `${level}（默认）` : level,
  }))
}

export function initialReviewLevel(model: AiModelEntry | undefined): string {
  return model?.reasoning?.default ?? ''
}

/** "842 ms · 1276 tokens · ¥0.0034" — missing prices are called out, never guessed. */
export function reviewCostLine(review: AiFrameReviewApiResponse): string {
  const parts: string[] = []
  if (review.latency_ms != null) parts.push(`${review.latency_ms} ms`)
  parts.push(`${review.prompt_tokens + review.completion_tokens} tokens`)
  if (review.estimated_cost == null) parts.push('未配置单价')
  else parts.push(`${review.currency} ${review.estimated_cost.toFixed(4)}`)
  return parts.join(' · ')
}
