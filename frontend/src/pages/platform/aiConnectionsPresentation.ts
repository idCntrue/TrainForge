import { parseServerTime } from '../../time'
import type { AiCapabilityInfo, AiConnection, AiModelEntry } from '../../api'

const apiStyleLabels: Record<string, string> = {
  openai_chat: 'Chat Completions',
  openai_responses: 'OpenAI Responses',
  anthropic_messages: 'Anthropic Messages',
}

export function apiStyleLabel(style: string | null | undefined): string {
  if (!style) return apiStyleLabels.openai_chat
  return apiStyleLabels[style] ?? style
}

export interface CapabilityBadge {
  key: 'text' | 'vision'
  label: string
  status: 'ok' | 'uncertain' | 'failed' | 'unverified'
  tone: 'success' | 'warning' | 'error' | 'default'
  detail: string
}

/** Reads the stored probe results; "verified" only means measured, not judged. */
export function capabilityBadges(connection: AiConnection): CapabilityBadge[] {
  return (['text', 'vision'] as const).map((key) => {
    const info: AiCapabilityInfo | undefined = connection.capabilities?.[key]
    if (!info || info.status === 'unverified' || !info.status) {
      return { key, label: key === 'text' ? '文本' : '视觉', status: 'unverified', tone: 'default', detail: '还没有实测过' }
    }
    const status = info.status as CapabilityBadge['status']
    const tone = status === 'ok' ? 'success' : status === 'uncertain' ? 'warning' : 'error'
    const base = key === 'text' ? '文本' : '视觉'
    const label = status === 'ok' ? `${base} ✓` : status === 'uncertain' ? `${base} ?` : `${base} ✕`
    const detailParts = [info.message]
    if (info.model) detailParts.push(`模型 ${info.model}`)
    if (info.level) detailParts.push(`推理档 ${info.level}`)
    if (info.sample) detailParts.push(`回显：${info.sample}`)
    return { key, label, status, tone, detail: detailParts.filter(Boolean).join(' · ') }
  })
}

export function reasoningSummary(model: AiModelEntry | undefined | null): string | null {
  const reasoning = model?.reasoning
  if (!reasoning || reasoning.mode === 'none' || !reasoning.levels.length) return null
  const unit = reasoning.mode === 'budget' ? 'tokens' : ''
  const levels = reasoning.levels.join('/')
  return reasoning.mode === 'effort'
    ? `推理档位 ${levels}${reasoning.default ? `，默认 ${reasoning.default}` : ''}`
    : `思考预算 ${levels}${unit ? ` ${unit}` : ''}${reasoning.default ? `，默认 ${reasoning.default}` : ''}`
}

const currencySymbols: Record<string, string> = { CNY: '¥', USD: '$', EUR: '€', JPY: '¥' }

export function formatAiTokens(value: number): string {
  if (!Number.isFinite(value) || value <= 0) return '0'
  if (value >= 1_000_000) return `${(value / 1_000_000).toFixed(value >= 10_000_000 ? 0 : 1)}M`
  if (value >= 10_000) return `${(value / 1_000).toFixed(value >= 100_000 ? 0 : 1)}k`
  return String(Math.round(value))
}

export function formatAiCostValue(currency: string, amount: number): string {
  const symbol = currencySymbols[currency] ?? `${currency} `
  const decimals = amount > 0 && amount < 0.0001 ? 6 : 4
  return `${symbol}${amount.toFixed(decimals).replace(/\.?0+$/, '') || '0'}`
}

export function formatAiCost(costs: Record<string, number> | null | undefined): string {
  if (!costs) return '—'
  const entries = Object.entries(costs).filter(([, amount]) => Number.isFinite(amount))
  if (!entries.length) return '—'
  return entries.map(([currency, amount]) => formatAiCostValue(currency, amount)).join(' · ')
}

export interface ConnectionStatus {
  tone: 'success' | 'warning' | 'error' | 'default'
  label: string
  detail: string
}

export function connectionStatus(connection: AiConnection): ConnectionStatus {
  if (!connection.enabled) return { tone: 'default', label: '已停用', detail: '不会用于新任务' }
  if (!connection.last_test) return { tone: 'warning', label: '未验证', detail: '还没测试过连接' }
  if (connection.last_test.status === 'ok') {
    return {
      tone: 'success',
      label: '连接正常',
      detail: connection.last_test.latency_ms != null ? `${connection.last_test.latency_ms} ms` : '已连通',
    }
  }
  return { tone: 'error', label: '连接失败', detail: connection.last_test.message || '上次测试失败' }
}

export function visionModelCount(models: AiModelEntry[]): number {
  return models.filter((model) => model.vision).length
}

export function quotaText(connection: AiConnection): string {
  if (!connection.daily_call_limit) return `今日 ${connection.today_calls} 次 · 不限`
  const remaining = Math.max(0, connection.daily_call_limit - connection.today_calls)
  return `今日 ${connection.today_calls}/${connection.daily_call_limit} 次 · 剩 ${remaining}`
}

export function quotaPercent(connection: AiConnection): number | null {
  if (!connection.daily_call_limit) return null
  return Math.min(100, Math.round((connection.today_calls / connection.daily_call_limit) * 100))
}

export function usageRangeLabel(days: number): string {
  if (days === 1) return '今日'
  return `近 ${days} 天`
}

const purposeLabels: Record<string, string> = {
  image_understanding: '图像理解',
  annotation_assist: '标注辅助',
  connection_test: '连接测试',
  capability_probe: '能力实测',
  other: '其他',
}

export function purposeLabel(purpose: string): string {
  return purposeLabels[purpose] ?? purpose
}

export function eventStatusLabel(status: string): string {
  return status === 'success' ? '成功' : '失败'
}

export function defaultModelLabel(connection: AiConnection): string {
  if (!connection.default_model) return '未设置'
  return connection.default_model
}

export function sortAiConnections(items: AiConnection[]): AiConnection[] {
  return [...items].sort((a, b) => {
    if (a.enabled !== b.enabled) return a.enabled ? -1 : 1
    return parseServerTime(b.updated_at) - parseServerTime(a.updated_at)
  })
}
