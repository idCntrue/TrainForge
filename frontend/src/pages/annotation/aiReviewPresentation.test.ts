import { describe, expect, it } from 'vitest'

import type { AiConnection, AiFrameReviewApiResponse, AiModelEntry } from '../../api'
import {
  findingKindLabel,
  initialReviewLevel,
  initialReviewModel,
  reasoningLevelOptions,
  reviewCostLine,
  reviewModelOptions,
  reviewVerdictPresentation,
} from './aiReviewPresentation'

function connection(models: AiModelEntry[], defaultModel: string | null = null): AiConnection {
  return {
    id: 'ai-1',
    name: '视觉接入点',
    base_url: 'https://example.com/v1',
    api_key_last4: '1234',
    api_style: 'openai_chat',
    auth_header: null,
    auth_prefix: null,
    default_model: defaultModel,
    models,
    capabilities: {},
    enabled: true,
    daily_call_limit: 0,
    currency: 'CNY',
    input_price_per_million: null,
    output_price_per_million: null,
    last_test: null,
    last_used_at: null,
    created_at: '2026-01-01T00:00:00Z',
    updated_at: '2026-01-01T00:00:00Z',
    today_calls: 0,
    today_tokens: 0,
    today_cost: null,
  }
}

function review(overrides: Partial<AiFrameReviewApiResponse> = {}): AiFrameReviewApiResponse {
  return {
    id: 'air-1',
    frame_id: 'frame-1',
    task_id: 'task-1',
    connection_id: 'ai-1',
    connection_name: '视觉接入点',
    model: 'vision-pro',
    level: 'high',
    verdict: 'suspect',
    summary: '右侧疑似漏标',
    findings: [],
    dropped: 0,
    shape_count: 3,
    prompt_tokens: 1100,
    completion_tokens: 120,
    estimated_cost: 0.0034,
    currency: 'CNY',
    latency_ms: 842,
    created_at: '2026-01-01T00:00:00Z',
    ...overrides,
  }
}

describe('AI review presentation', () => {
  it('labels finding kinds', () => {
    expect(findingKindLabel('missing')).toBe('漏标')
    expect(findingKindLabel('wrong_class')).toBe('类别错')
    expect(findingKindLabel('custom')).toBe('custom')
  })

  it('shows the verdict without softening findings', () => {
    expect(reviewVerdictPresentation(null).label).toBe('还没复核')
    expect(reviewVerdictPresentation(review({ verdict: 'ok', summary: '看起来可以' }))).toMatchObject({ label: '未发现明显问题', tone: 'success' })
    const suspect = reviewVerdictPresentation(review({ findings: [{ kind: 'missing', shape_id: null, ref: null, expected_class: null, message: '漏了', confidence: 0.6 }] }))
    expect(suspect).toMatchObject({ label: '存疑', tone: 'warning', detail: '右侧疑似漏标' })
  })

  it('puts vision models first but respects a saved default', () => {
    const models: AiModelEntry[] = [
      { id: 'text-only', vision: false },
      { id: 'vision-pro', vision: true },
    ]
    expect(reviewModelOptions(connection(models)).map((item) => item.id)).toEqual(['vision-pro', 'text-only'])
    expect(initialReviewModel(connection(models, 'text-only'))).toBe('text-only')
    expect(initialReviewModel(connection(models))).toBe('vision-pro')
    expect(initialReviewModel(undefined)).toBeUndefined()
  })

  it('offers reasoning levels only when configured', () => {
    const withReasoning: AiModelEntry = {
      id: 'vision-pro',
      vision: true,
      reasoning: { mode: 'effort', levels: ['low', 'high'], default: 'high' },
    }
    expect(reasoningLevelOptions(withReasoning)).toEqual([
      { value: 'low', label: 'low' },
      { value: 'high', label: 'high（默认）' },
    ])
    expect(initialReviewLevel(withReasoning)).toBe('high')
    expect(reasoningLevelOptions({ id: 'plain', vision: false })).toEqual([])
    expect(reasoningLevelOptions({ id: 'plain', vision: false, reasoning: { mode: 'none', levels: [], default: null } })).toEqual([])
  })

  it('reports tokens and never invents a price', () => {
    expect(reviewCostLine(review())).toBe('842 ms · 1220 tokens · CNY 0.0034')
    expect(reviewCostLine(review({ estimated_cost: null, latency_ms: null }))).toBe('1220 tokens · 未配置单价')
  })
})
