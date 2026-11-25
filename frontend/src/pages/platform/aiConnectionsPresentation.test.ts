import { describe, expect, it } from 'vitest'
import type { AiConnection } from '../../api'
import {
  apiStyleLabel,
  capabilityBadges,
  connectionStatus,
  defaultModelLabel,
  eventStatusLabel,
  formatAiCost,
  formatAiCostValue,
  formatAiTokens,
  purposeLabel,
  quotaPercent,
  quotaText,
  reasoningSummary,
  sortAiConnections,
  usageRangeLabel,
  visionModelCount,
} from './aiConnectionsPresentation'

function connection(overrides: Partial<AiConnection> = {}): AiConnection {
  return {
    id: 'conn-1',
    name: 'Qwen',
    base_url: 'https://dashscope.aliyuncs.com/compatible-mode/v1',
    api_key_last4: '3456',
    api_style: 'openai_chat',
    auth_header: null,
    auth_prefix: null,
    capabilities: {},
    default_model: 'qwen2.5-vl-72b-instruct',
    models: [
      { id: 'qwen2.5-vl-72b-instruct', vision: true },
      { id: 'qwen2.5-72b-instruct', vision: false },
    ],
    enabled: true,
    daily_call_limit: 100,
    currency: 'CNY',
    input_price_per_million: 2,
    output_price_per_million: 8,
    last_test: { status: 'ok', message: '连接成功', at: '2026-11-24T02:00:00+00:00', latency_ms: 42 },
    last_used_at: null,
    created_at: '2026-11-24T01:00:00+00:00',
    updated_at: '2026-11-24T02:00:00+00:00',
    today_calls: 10,
    today_tokens: 1500,
    today_cost: 0.006,
    ...overrides,
  }
}

describe('aiConnectionsPresentation', () => {
  it('formats token counts compactly without inventing precision', () => {
    expect(formatAiTokens(0)).toBe('0')
    expect(formatAiTokens(-5)).toBe('0')
    expect(formatAiTokens(999)).toBe('999')
    expect(formatAiTokens(1500)).toBe('1500')
    expect(formatAiTokens(15_000)).toBe('15.0k')
    expect(formatAiTokens(150_000)).toBe('150k')
    expect(formatAiTokens(1_500_000)).toBe('1.5M')
    expect(formatAiTokens(25_000_000)).toBe('25M')
  })

  it('formats cost per currency and never combines different currencies', () => {
    expect(formatAiCostValue('CNY', 0.006)).toBe('¥0.006')
    expect(formatAiCostValue('USD', 12)).toBe('$12')
    expect(formatAiCostValue('CNY', 0)).toBe('¥0')
    expect(formatAiCostValue('HKD', 3.5)).toBe('HKD 3.5')
    expect(formatAiCost({ CNY: 0.006, USD: 2 })).toBe('¥0.006 · $2')
    expect(formatAiCost({})).toBe('—')
    expect(formatAiCost(null)).toBe('—')
  })

  it('describes connection status from the last probe', () => {
    expect(connectionStatus(connection())).toEqual({ tone: 'success', label: '连接正常', detail: '42 ms' })
    expect(connectionStatus(connection({ enabled: false })).label).toBe('已停用')
    expect(connectionStatus(connection({ last_test: null })).label).toBe('未验证')
    expect(connectionStatus(connection({
      last_test: { status: 'failed', message: 'API Key 无效或已过期（401）', at: null, latency_ms: null },
    }))).toEqual({ tone: 'error', label: '连接失败', detail: 'API Key 无效或已过期（401）' })
  })

  it('counts vision models and shows the default model honestly', () => {
    expect(visionModelCount(connection().models)).toBe(1)
    expect(visionModelCount([])).toBe(0)
    expect(defaultModelLabel(connection())).toBe('qwen2.5-vl-72b-instruct')
    expect(defaultModelLabel(connection({ default_model: null }))).toBe('未设置')
  })

  it('shows quota usage and treats zero as unbounded', () => {
    expect(quotaText(connection())).toBe('今日 10/100 次 · 剩 90')
    expect(quotaText(connection({ today_calls: 120 }))).toBe('今日 120/100 次 · 剩 0')
    expect(quotaText(connection({ daily_call_limit: 0 }))).toBe('今日 10 次 · 不限')
    expect(quotaPercent(connection())).toBe(10)
    expect(quotaPercent(connection({ today_calls: 500 }))).toBe(100)
    expect(quotaPercent(connection({ daily_call_limit: 0 }))).toBeNull()
  })

  it('labels usage ranges, purposes and statuses', () => {
    expect(usageRangeLabel(1)).toBe('今日')
    expect(usageRangeLabel(7)).toBe('近 7 天')
    expect(purposeLabel('image_understanding')).toBe('图像理解')
    expect(purposeLabel('capability_probe')).toBe('能力实测')
    expect(purposeLabel('custom-purpose')).toBe('custom-purpose')
    expect(eventStatusLabel('success')).toBe('成功')
    expect(eventStatusLabel('failed')).toBe('失败')
  })

  it('labels the wire protocol and measured capabilities', () => {
    expect(apiStyleLabel('openai_chat')).toBe('Chat Completions')
    expect(apiStyleLabel('openai_responses')).toBe('OpenAI Responses')
    expect(apiStyleLabel('anthropic_messages')).toBe('Anthropic Messages')

    const unverified = capabilityBadges(connection())
    expect(unverified.map((badge) => badge.status)).toEqual(['unverified', 'unverified'])

    const measured = capabilityBadges(connection({
      capabilities: {
        text: { status: 'ok', message: '实测通过', at: null, latency_ms: 88, sample: 'OK', model: 'm', level: null },
        vision: { status: 'uncertain', message: '调用成功但回答与预期不符', at: null, latency_ms: 120, sample: 'blue', model: 'm', level: 'high' },
      },
    }))
    expect(measured[0]).toMatchObject({ label: '文本 ✓', tone: 'success' })
    expect(measured[1]).toMatchObject({ label: '视觉 ?', tone: 'warning' })
    expect(measured[1].detail).toContain('推理档 high')
  })

  it('summarises per-model reasoning levels without inventing them', () => {
    expect(reasoningSummary(undefined)).toBeNull()
    expect(reasoningSummary({ id: 'm', vision: false })).toBeNull()
    expect(reasoningSummary({
      id: 'm', vision: false,
      reasoning: { mode: 'effort', levels: ['low', 'high'], default: 'high' },
    })).toBe('推理档位 low/high，默认 high')
    expect(reasoningSummary({
      id: 'm', vision: false,
      reasoning: { mode: 'budget', levels: ['1024', '4096'], default: '4096' },
    })).toBe('思考预算 1024/4096 tokens，默认 4096')
  })

  it('sorts enabled connections first, then most recently updated', () => {
    const sorted = sortAiConnections([
      connection({ id: 'disabled-new', enabled: false, updated_at: '2026-11-24T05:00:00+00:00' }),
      connection({ id: 'enabled-old', enabled: true, updated_at: '2026-11-24T01:00:00+00:00' }),
      connection({ id: 'enabled-new', enabled: true, updated_at: '2026-11-24T04:00:00+00:00' }),
    ])
    expect(sorted.map((item) => item.id)).toEqual(['enabled-new', 'enabled-old', 'disabled-new'])
  })
})
