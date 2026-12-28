import { formatBeijingDateTime } from '../../time'
import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  Alert, Button, Checkbox, Collapse, Descriptions, Drawer, Empty, Form, Input, InputNumber,
  Modal, Segmented, Select, Space, Spin, Switch, Table, Tabs, Tag, Tooltip, message,
} from 'antd'
import type { ColumnsType } from 'antd/es/table'
import {
  Bar, CartesianGrid, ComposedChart, Legend, Line, ResponsiveContainer, Tooltip as ChartTooltip,
  XAxis, YAxis,
} from 'recharts'
import {
  Activity, Bot, Coins, Cpu, KeyRound, Pencil, Plus, RefreshCw, ScanEye, Trash2, Zap,
} from 'lucide-react'
import './AiConnectionsPage.css'

import { api } from '../../api'
import type {
  AiApiStyle, AiCapabilityInfo, AiConnection, AiConnectionInput, AiConnectionPatch,
  AiModelEntry, AiModelReasoning, AiUsageEvent, AiUsageSummary,
} from '../../api'
import { MetricStrip } from '../../components/platform/MetricStrip'
import { PageHeader } from '../../components/platform/PageHeader'
import {
  apiStyleLabel, capabilityBadges, connectionStatus, defaultModelLabel, eventStatusLabel,
  formatAiCost, formatAiTokens, purposeLabel, quotaPercent, quotaText, reasoningSummary,
  sortAiConnections, usageRangeLabel, visionModelCount,
} from './aiConnectionsPresentation'

const apiStyleOptions: Array<{ label: string; value: AiApiStyle; hint: string }> = [
  {
    label: 'OpenAI Chat Completions 兼容',
    value: 'openai_chat',
    hint: '绝大多数服务商用这个：OpenAI、DeepSeek、通义千问兼容模式、智谱、Moonshot、OpenRouter、vLLM、Ollama',
  },
  {
    label: 'OpenAI Responses',
    value: 'openai_responses',
    hint: 'OpenAI 新接口 /v1/responses，支持 reasoning.effort',
  },
  {
    label: 'Anthropic Messages',
    value: 'anthropic_messages',
    hint: 'Claude 官方 /v1/messages，鉴权头 x-api-key，支持 thinking.budget_tokens',
  },
]

const reasoningPresets: Record<string, AiModelReasoning> = {
  effort: { mode: 'effort', levels: ['minimal', 'low', 'medium', 'high'], default: 'medium' },
  budget: { mode: 'budget', levels: ['1024', '4096', '8192', '16384'], default: '4096' },
}

const providerPresets: Array<{ label: string; value: string; style?: AiApiStyle }> = [
  { label: 'OpenAI', value: 'https://api.openai.com/v1' },
  { label: 'OpenAI（Responses 接口）', value: 'https://api.openai.com/v1', style: 'openai_responses' },
  { label: 'Anthropic Claude', value: 'https://api.anthropic.com/v1', style: 'anthropic_messages' },
  { label: 'DeepSeek', value: 'https://api.deepseek.com/v1' },
  { label: '通义千问（兼容模式）', value: 'https://dashscope.aliyuncs.com/compatible-mode/v1' },
  { label: '智谱 GLM', value: 'https://open.bigmodel.cn/api/paas/v4' },
  { label: 'Moonshot', value: 'https://api.moonshot.cn/v1' },
  { label: 'OpenRouter', value: 'https://openrouter.ai/api/v1' },
  { label: '硅基流动', value: 'https://api.siliconflow.cn/v1' },
  { label: '本地 vLLM', value: 'http://127.0.0.1:8000/v1' },
  { label: '本地 Ollama', value: 'http://127.0.0.1:11434/v1' },
]

interface EditorState {
  open: boolean
  record?: AiConnection
}

interface ModelsState {
  open: boolean
  record?: AiConnection
  models: AiModelEntry[]
  search: string
  defaultModel: string | null
}

interface ProbeState {
  open: boolean
  record?: AiConnection
  model: string
  level: string | null
  checks: Array<'text' | 'vision'>
  running: boolean
  results: Record<string, AiCapabilityInfo> | null
}

function mergeCosts(...maps: Array<Record<string, number> | null | undefined>): Record<string, number> {
  const merged: Record<string, number> = {}
  for (const map of maps) {
    if (!map) continue
    for (const [currency, amount] of Object.entries(map)) {
      merged[currency] = (merged[currency] ?? 0) + amount
    }
  }
  return merged
}

function connectionInput(values: any): AiConnectionInput {
  return {
    name: String(values.name ?? '').trim(),
    base_url: String(values.base_url ?? '').trim(),
    api_key: String(values.api_key ?? '').trim(),
    api_style: (values.api_style ?? 'openai_chat') as AiApiStyle,
    auth_header: String(values.auth_header ?? '').trim() || null,
    auth_prefix: values.auth_no_prefix
      ? ''
      : values.auth_prefix == null
        ? null
        : String(values.auth_prefix),
    daily_call_limit: Number(values.daily_call_limit ?? 0),
    currency: String(values.currency ?? 'CNY').trim() || 'CNY',
    input_price_per_million: values.input_price_per_million ?? null,
    output_price_per_million: values.output_price_per_million ?? null,
  }
}

export default function AiConnectionsPage() {
  const [connections, setConnections] = useState<AiConnection[]>([])
  const [loading, setLoading] = useState(true)
  const [busyId, setBusyId] = useState<string>()
  const [tab, setTab] = useState('connections')
  const [editor, setEditor] = useState<EditorState>({ open: false })
  const [saving, setSaving] = useState(false)
  const [modelsState, setModelsState] = useState<ModelsState>({ open: false, models: [], search: '', defaultModel: null })
  const [form] = Form.useForm()
  const apiStyleValue = Form.useWatch('api_style', form) as AiApiStyle | undefined

  const [usageDays, setUsageDays] = useState(7)
  const [usage, setUsage] = useState<AiUsageSummary>()
  const [usageLoading, setUsageLoading] = useState(false)
  const [events, setEvents] = useState<AiUsageEvent[]>([])
  const [eventsTotal, setEventsTotal] = useState(0)
  const [eventsPage, setEventsPage] = useState(1)
  const [eventsLoading, setEventsLoading] = useState(false)

  const loadConnections = useCallback(async () => {
    const items = await api.listAiConnections()
    setConnections(sortAiConnections(items))
  }, [])

  useEffect(() => {
    setLoading(true)
    void loadConnections()
      .catch((error) => message.error(error instanceof Error ? error.message : '读取 AI 接入失败'))
      .finally(() => setLoading(false))
  }, [loadConnections])

  const loadUsage = useCallback(async (days: number) => {
    setUsageLoading(true)
    try {
      setUsage(await api.getAiUsageSummary(days))
    } catch (error) {
      message.error(error instanceof Error ? error.message : '读取用量失败')
    } finally {
      setUsageLoading(false)
    }
  }, [])

  const loadEvents = useCallback(async (page: number) => {
    setEventsLoading(true)
    try {
      const result = await api.listAiUsageEvents(50, (page - 1) * 50)
      setEvents(result.items)
      setEventsTotal(result.total)
    } catch (error) {
      message.error(error instanceof Error ? error.message : '读取调用记录失败')
    } finally {
      setEventsLoading(false)
    }
  }, [])

  useEffect(() => {
    if (tab === 'usage' && !usage) void loadUsage(usageDays)
    if (tab === 'events') void loadEvents(eventsPage)
  }, [tab, usage, usageDays, eventsPage, loadUsage, loadEvents])

  const openCreate = () => {
    form.resetFields()
    form.setFieldsValue({ currency: 'CNY', daily_call_limit: 0, api_style: 'openai_chat' })
    setEditor({ open: true })
  }

  const openEdit = (record: AiConnection) => {
    form.resetFields()
    form.setFieldsValue({
      name: record.name,
      base_url: record.base_url,
      api_key: '',
      api_style: record.api_style,
      auth_header: record.auth_header ?? '',
      auth_prefix: record.auth_prefix ?? undefined,
      auth_no_prefix: record.auth_prefix === '',
      currency: record.currency,
      daily_call_limit: record.daily_call_limit,
      input_price_per_million: record.input_price_per_million,
      output_price_per_million: record.output_price_per_million,
    })
    setEditor({ open: true, record })
  }

  const saveEditor = async () => {
    const values = await form.validateFields()
    setSaving(true)
    try {
      if (editor.record) {
        const patch: AiConnectionPatch = {
          name: values.name,
          base_url: values.base_url,
          api_style: values.api_style ?? 'openai_chat',
          auth_header: String(values.auth_header ?? '').trim() || null,
          auth_prefix: values.auth_no_prefix
            ? ''
            : values.auth_prefix == null
              ? null
              : String(values.auth_prefix),
          daily_call_limit: Number(values.daily_call_limit ?? 0),
          currency: values.currency,
          input_price_per_million: values.input_price_per_million ?? null,
          output_price_per_million: values.output_price_per_million ?? null,
        }
        const key = String(values.api_key ?? '').trim()
        if (key) patch.api_key = key
        await api.updateAiConnection(editor.record.id, patch)
        message.success('接入点已保存')
      } else {
        const created = await api.createAiConnection(connectionInput(values))
        message.success('接入点已创建，正在测试连接…')
        try {
          const tested = await api.testAiConnection(created.id)
          message.success(`连接成功：${tested.message}`)
        } catch (error) {
          message.warning(error instanceof Error ? error.message : '连接测试失败，可稍后重试')
        }
      }
      setEditor({ open: false })
      await loadConnections()
    } catch (error) {
      message.error(error instanceof Error ? error.message : '保存失败')
    } finally {
      setSaving(false)
    }
  }

  const testConnection = async (record: AiConnection) => {
    setBusyId(record.id)
    try {
      const result = await api.testAiConnection(record.id)
      message.success(`${result.message}${result.latency_ms != null ? `（${result.latency_ms} ms）` : ''}`)
      await loadConnections()
    } catch (error) {
      message.error(error instanceof Error ? error.message : '连接测试失败')
      await loadConnections().catch(() => undefined)
    } finally {
      setBusyId(undefined)
    }
  }

  const refreshModels = async (record: AiConnection) => {
    setBusyId(record.id)
    try {
      const result = await api.refreshAiModels(record.id)
      message.success(result.message)
      await loadConnections()
      setModelsState((state) => state.open && state.record?.id === record.id
        ? { ...state, models: result.models }
        : state)
    } catch (error) {
      message.error(error instanceof Error ? error.message : '刷新模型列表失败')
      await loadConnections().catch(() => undefined)
    } finally {
      setBusyId(undefined)
    }
  }

  const removeConnection = (record: AiConnection) => {
    Modal.confirm({
      title: `删除接入点「${record.name}」？`,
      content: '删除后 API Key 立即不可用；已有的调用记录会保留，便于核对历史用量。',
      okText: '删除',
      okButtonProps: { danger: true },
      cancelText: '取消',
      onOk: async () => {
        try {
          await api.deleteAiConnection(record.id)
          message.success('接入点已删除')
          await loadConnections()
        } catch (error) {
          message.error(error instanceof Error ? error.message : '删除失败')
        }
      },
    })
  }

  const openModels = (record: AiConnection) => {
    setModelsState({
      open: true,
      record,
      models: record.models.map((item) => ({ ...item })),
      search: '',
      defaultModel: record.default_model,
    })
  }

  const [probe, setProbe] = useState<ProbeState>({
    open: false, model: '', level: null, checks: ['text', 'vision'], running: false, results: null,
  })

  const openProbe = (record: AiConnection) => {
    const model = record.default_model ?? record.models[0]?.id ?? ''
    const reasoning = record.models.find((item) => item.id === model)?.reasoning
    setProbe({
      open: true,
      record,
      model,
      level: reasoning && reasoning.mode !== 'none' ? reasoning.default : null,
      checks: ['text', 'vision'],
      running: false,
      results: null,
    })
  }

  const runProbe = async () => {
    const record = probe.record
    if (!record || !probe.model) {
      message.warning('请先选择要实测的模型')
      return
    }
    setProbe((state) => ({ ...state, running: true, results: null }))
    try {
      const result = await api.probeAiConnection(record.id, {
        model: probe.model,
        checks: probe.checks,
        level: probe.level ?? undefined,
      })
      setProbe((state) => ({ ...state, running: false, results: result.results }))
      await loadConnections()
    } catch (error) {
      setProbe((state) => ({ ...state, running: false }))
      message.error(error instanceof Error ? error.message : '能力实测失败')
      await loadConnections().catch(() => undefined)
    }
  }

  const saveModels = async () => {
    if (!modelsState.record) return
    setSaving(true)
    try {
      await api.setAiModels(modelsState.record.id, modelsState.models)
      if (modelsState.defaultModel !== modelsState.record.default_model) {
        await api.updateAiConnection(modelsState.record.id, { default_model: modelsState.defaultModel })
      }
      message.success('模型清单已保存')
      setModelsState((state) => ({ ...state, open: false }))
      await loadConnections()
    } catch (error) {
      message.error(error instanceof Error ? error.message : '保存模型清单失败')
    } finally {
      setSaving(false)
    }
  }

  const totals = useMemo(() => {
    const enabled = connections.filter((item) => item.enabled)
    return {
      count: connections.length,
      enabled: enabled.length,
      healthy: connections.filter((item) => item.last_test?.status === 'ok').length,
      todayCalls: connections.reduce((sum, item) => sum + item.today_calls, 0),
      todayTokens: connections.reduce((sum, item) => sum + item.today_tokens, 0),
      vision: connections.reduce((sum, item) => sum + visionModelCount(item.models), 0),
    }
  }, [connections])

  const connectionColumns: ColumnsType<AiConnection> = [
    {
      title: '接入点', dataIndex: 'name', key: 'name', width: '15%',
      render: (_value, record) => (
        <div className="ai-connection-name">
          <Tooltip title={record.name}><strong>{record.name}</strong></Tooltip>
          <Space size={4} wrap={false}>
            {!record.enabled && <Tag>停用</Tag>}
            <Tooltip title={apiStyleOptions.find((item) => item.value === record.api_style)?.hint}>
              <Tag color="geekblue">{apiStyleLabel(record.api_style)}</Tag>
            </Tooltip>
            <Tag color="blue">尾号 {record.api_key_last4 || '****'}</Tag>
          </Space>
        </div>
      ),
    },
    {
      title: '接口地址', dataIndex: 'base_url', key: 'base_url', width: '13%',
      render: (value: string) => <Tooltip title={value}><span className="ai-connection-url">{value}</span></Tooltip>,
    },
    {
      title: '默认模型', key: 'default_model', width: '12%',
      render: (_value, record) => (
        <Tooltip title={defaultModelLabel(record)}>
          <span className="ai-connection-url">{defaultModelLabel(record)}</span>
        </Tooltip>
      ),
    },
    {
      title: '模型', key: 'models', width: '9%',
      render: (_value, record) => (
        <Space size={4} wrap>
          <Tag>{record.models.length} 个</Tag>
          {visionModelCount(record.models) > 0 && <Tag color="purple">{visionModelCount(record.models)} 视觉</Tag>}
        </Space>
      ),
    },
    {
      title: '今日用量', key: 'today', width: '12%',
      render: (_value, record) => {
        const percent = quotaPercent(record)
        return (
          <div className="ai-quota-cell">
            <span>{quotaText(record)}</span>
            {percent != null && <span className={`ai-quota-bar${percent >= 90 ? ' danger' : ''}`}><i style={{ width: `${percent}%` }} /></span>}
            <small>{formatAiTokens(record.today_tokens)} tokens{record.today_cost != null ? ` · ${formatAiCost({ [record.currency]: record.today_cost })}` : ''}</small>
          </div>
        )
      },
    },
    {
      title: '状态 / 实测', key: 'status', width: '13%',
      render: (_value, record) => {
        const status = connectionStatus(record)
        return (
          <div className="ai-status-cell">
            <Tooltip title={status.detail}>
              <Tag color={status.tone === 'success' ? 'success' : status.tone === 'error' ? 'error' : status.tone === 'warning' ? 'warning' : 'default'}>
                {status.label}
              </Tag>
              {record.last_test?.status === 'ok' && record.last_test.latency_ms != null && (
                <small className="ai-status-detail">{record.last_test.latency_ms} ms</small>
              )}
            </Tooltip>
            <Space size={4} wrap={false}>
              {capabilityBadges(record).map((badge) => (
                <Tooltip key={badge.key} title={badge.detail}>
                  <Tag color={badge.tone === 'success' ? 'success' : badge.tone === 'warning' ? 'warning' : badge.tone === 'error' ? 'error' : 'default'}>
                    {badge.label}
                  </Tag>
                </Tooltip>
              ))}
            </Space>
          </div>
        )
      },
    },
    {
      title: '最近使用', key: 'last_used_at', width: '10%',
      render: (_value, record) => record.last_used_at ? formatBeijingDateTime(record.last_used_at, 'MM-DD HH:mm') : '从未使用',
    },
    {
      title: '操作', key: 'actions', width: '16%', align: 'right',
      render: (_value, record) => (
        <Space size={0} wrap={false} className="ai-actions">
          <Tooltip title="测试连接并读取模型列表">
            <Button type="text" size="small" aria-label="测试连接并读取模型列表" icon={<Zap size={15} />} loading={busyId === record.id} onClick={() => void testConnection(record)} />
          </Tooltip>
          <Tooltip title="刷新模型列表">
            <Button type="text" size="small" aria-label="刷新模型列表" icon={<RefreshCw size={15} />} loading={busyId === record.id} onClick={() => void refreshModels(record)} />
          </Tooltip>
          <Tooltip title="模型与推理档位">
            <Button type="text" size="small" aria-label="模型与推理档位" icon={<Cpu size={15} />} onClick={() => openModels(record)} />
          </Tooltip>
          <Tooltip title="实测文本与视觉">
            <Button type="text" size="small" aria-label="实测文本与视觉" icon={<ScanEye size={15} />} onClick={() => openProbe(record)} />
          </Tooltip>
          <Tooltip title="编辑接入点">
            <Button type="text" size="small" aria-label="编辑接入点" icon={<Pencil size={15} />} onClick={() => openEdit(record)} />
          </Tooltip>
          <Tooltip title="删除">
            <Button type="text" size="small" danger aria-label="删除接入点" icon={<Trash2 size={15} />} onClick={() => removeConnection(record)} />
          </Tooltip>
        </Space>
      ),
    },
  ]

  const patchModel = (id: string, patch: Partial<AiModelEntry>) => {
    setModelsState((state) => ({
      ...state,
      models: state.models.map((item) => (item.id === id ? { ...item, ...patch } : item)),
    }))
  }

  const setModelReasoning = (id: string, reasoning: AiModelReasoning | null) => {
    patchModel(id, { reasoning })
  }

  const modelColumns: ColumnsType<AiModelEntry> = [
    { title: '模型 ID', dataIndex: 'id', key: 'id', ellipsis: true },
    {
      title: '支持图像', dataIndex: 'vision', key: 'vision', width: 96,
      render: (vision: boolean, record) => (
        <Switch size="small" checked={vision} onChange={(checked) => patchModel(record.id, { vision: checked })} />
      ),
    },
    {
      title: '推理控制（不同模型档位不同，按服务商文档填）', key: 'reasoning', width: 360,
      render: (_value, record) => {
        const reasoning = record.reasoning
        const mode = reasoning?.mode ?? 'none'
        return (
          <Space direction="vertical" size={4} style={{ width: '100%' }}>
            <Select
              size="small"
              value={mode}
              style={{ width: '100%' }}
              onChange={(value: string) => {
                if (value === 'none') setModelReasoning(record.id, null)
                else setModelReasoning(record.id, { ...reasoningPresets[value] })
              }}
              options={[
                { label: '不支持 / 不设置', value: 'none' },
                { label: '档位（effort：minimal/low/medium/high）', value: 'effort' },
                { label: '预算（thinking budget，单位 tokens）', value: 'budget' },
              ]}
            />
            {mode !== 'none' && (
              <>
                <Input
                  size="small"
                  value={(reasoning?.levels ?? []).join(', ')}
                  placeholder={mode === 'budget' ? '1024, 4096, 8192' : 'low, medium, high'}
                  onChange={(event) => {
                    const levels = event.target.value
                      .split(/[,，\s]+/)
                      .map((item) => item.trim())
                      .filter(Boolean)
                    setModelReasoning(record.id, {
                      mode,
                      levels,
                      default: reasoning?.default && levels.includes(reasoning.default) ? reasoning.default : levels[0] ?? null,
                    })
                  }}
                />
                <Select
                  size="small"
                  style={{ width: '100%' }}
                  placeholder="默认档位"
                  value={reasoning?.default ?? undefined}
                  onChange={(value: string | undefined) => setModelReasoning(record.id, {
                    mode,
                    levels: reasoning?.levels ?? [],
                    default: value ?? null,
                  })}
                  options={(reasoning?.levels ?? []).map((level) => ({ label: `默认 ${level}`, value: level }))}
                />
              </>
            )}
          </Space>
        )
      },
    },
    {
      title: '默认模型', key: 'default', width: 116,
      render: (_value, record) => (
        <Button
          size="small"
          type={modelsState.defaultModel === record.id ? 'primary' : 'default'}
          onClick={() => setModelsState((state) => ({ ...state, defaultModel: record.id }))}
        >
          {modelsState.defaultModel === record.id ? '当前默认' : '设为默认'}
        </Button>
      ),
    },
  ]

  const filteredModels = modelsState.models.filter((item) => item.id.toLowerCase().includes(modelsState.search.trim().toLowerCase()))

  const probeReasoning = probe.record?.models.find((item) => item.id === probe.model)?.reasoning
  const probeLevelOptions = probeReasoning && probeReasoning.mode !== 'none' ? probeReasoning.levels : []

  const usageChart = (usage?.daily ?? []).map((item) => ({
    date: item.date.slice(5),
    calls: item.calls,
    tokens: item.total_tokens,
  }))

  const usageTotals = usage?.totals
  const successRate = usageTotals?.calls ? Math.round((usageTotals.success_calls / usageTotals.calls) * 100) : null
  const usageCost = mergeCosts(usageTotals?.cost_by_currency)

  const usageBuckets = (items: AiUsageSummary['by_connection'] = []) => (
    <Table
      size="small"
      rowKey="key"
      pagination={false}
      dataSource={items}
      locale={{ emptyText: '该时间段内没有调用' }}
      columns={[
        { title: '名称', dataIndex: 'label', key: 'label', ellipsis: true },
        { title: '调用', dataIndex: 'calls', key: 'calls', width: 100 },
        { title: 'Tokens', key: 'tokens', width: 120, render: (_v, row) => formatAiTokens(row.total_tokens) },
        { title: '估算花费', key: 'cost', width: 160, render: (_v, row) => formatAiCost(row.cost_by_currency) },
      ]}
    />
  )

  const eventColumns: ColumnsType<AiUsageEvent> = [
    { title: '时间', dataIndex: 'created_at', key: 'created_at', width: 170, render: (value: string) => formatBeijingDateTime(value) },
    { title: '接入点', dataIndex: 'connection_name', key: 'connection_name', width: 180, ellipsis: true },
    { title: '模型', dataIndex: 'model', key: 'model', width: 220, ellipsis: true },
    { title: '用途', dataIndex: 'purpose', key: 'purpose', width: 120, render: (value: string) => purposeLabel(value) },
    {
      title: '状态', dataIndex: 'status', key: 'status', width: 90,
      render: (value: string) => <Tag color={value === 'success' ? 'success' : 'error'}>{eventStatusLabel(value)}</Tag>,
    },
    { title: 'Tokens', key: 'tokens', width: 100, render: (_v, row) => formatAiTokens(row.total_tokens) },
    { title: '耗时', key: 'latency', width: 100, render: (_v, row) => row.latency_ms != null ? `${row.latency_ms} ms` : '—' },
    { title: '错误码', dataIndex: 'error_code', key: 'error_code', width: 140, render: (value: string | null) => value || '—' },
  ]

  return (
    <>
      <div className="platform-stack ai-page">
      <PageHeader
        title="AI 接入"
        description="管理你自己的模型服务接入点、模型清单和调用额度。接入点与用量按账号隔离，超级管理员也无法查看其他人的数据。"
        actions={<Button type="primary" icon={<Plus size={15} />} onClick={openCreate}>新建接入点</Button>}
      />

      <MetricStrip items={[
        { label: '接入点', value: totals.count, detail: `${totals.enabled} 个启用 · ${totals.healthy} 个连接正常`, icon: Bot, tone: 'green' },
        { label: '今日调用', value: totals.todayCalls, detail: '所有接入点合计', icon: Zap, tone: 'blue' },
        { label: '今日 Tokens', value: formatAiTokens(totals.todayTokens), detail: '输入 + 输出', icon: Activity, tone: 'teal' },
        { label: '已识别视觉模型', value: totals.vision, detail: '可用于图像理解', icon: ScanEye, tone: 'amber' },
      ]} />

      <Tabs
        className="ai-tabs"
        activeKey={tab}
        onChange={setTab}
        items={[
          {
            key: 'connections',
            label: '接入点',
            children: (
              <>
                <Alert
                  type="info"
                  showIcon
                  className="ai-privacy-alert"
                  message="只有你能看到这里的接入点"
                  description="API Key 加密存储，页面和接口都只显示尾号；即使超级管理员也没有查看他人接入点的入口。删除接入点后 Key 立即失效，历史调用记录仍保留。"
                />
                <Table
                  rowKey="id"
                  size="middle"
                  loading={loading}
                  columns={connectionColumns}
                  dataSource={connections}
                  className="ai-connections-table"
                  tableLayout="fixed"
                  locale={{ emptyText: <Empty description="还没有接入点。新建后填入 OpenAI 兼容地址和 API Key，平台会帮你列出可用模型。" /> }}
                  expandable={{
                    expandedRowRender: (record) => (
                      <Descriptions size="small" column={2} items={[
                        { key: 'api_key', label: 'API Key', children: `尾号 ${record.api_key_last4 || '****'}（明文不展示）` },
                        { key: 'api_style', label: '接口类型', children: apiStyleLabel(record.api_style) },
                        { key: 'auth', label: '鉴权头', children: record.auth_header ? `${record.auth_header}（自定义）` : '跟随接口类型' },
                        { key: 'reasoning', label: '默认模型推理', children: reasoningSummary(record.models.find((item) => item.id === record.default_model)) ?? '未配置' },
                        { key: 'tested', label: '上次测试', children: record.last_test ? `${formatBeijingDateTime(record.last_test.at, 'YYYY-MM-DD HH:mm')} · ${record.last_test.message}` : '未测试' },
                        { key: 'pricing', label: '单价（每百万 tokens）', children: `输入 ${record.input_price_per_million ?? '未填'} / 输出 ${record.output_price_per_million ?? '未填'} ${record.currency}` },
                        { key: 'created', label: '创建时间', children: formatBeijingDateTime(record.created_at, 'YYYY-MM-DD HH:mm') },
                      ]} />
                    ),
                  }}
                />
              </>
            ),
          },
          {
            key: 'usage',
            label: '用量与额度',
            children: (
              <Spin spinning={usageLoading}>
                <div className="ai-usage-toolbar">
                  <Segmented
                    value={usageDays}
                    onChange={(value) => { setUsageDays(Number(value)); void loadUsage(Number(value)) }}
                    options={[{ label: '今日', value: 1 }, { label: '近 7 天', value: 7 }, { label: '近 30 天', value: 30 }, { label: '近 90 天', value: 90 }]}
                  />
                  <Button icon={<RefreshCw size={14} />} onClick={() => void loadUsage(usageDays)}>刷新</Button>
                </div>
                <MetricStrip items={[
                  { label: `${usageRangeLabel(usageDays)}调用`, value: usage?.totals.calls ?? 0, detail: successRate != null ? `成功率 ${successRate}%` : '还没有调用', icon: Activity, tone: 'blue' },
                  { label: 'Tokens', value: formatAiTokens(usage?.totals.total_tokens ?? 0), detail: `输入 ${formatAiTokens(usage?.totals.prompt_tokens ?? 0)} / 输出 ${formatAiTokens(usage?.totals.completion_tokens ?? 0)}`, icon: Cpu, tone: 'teal' },
                  { label: '估算花费', value: formatAiCost(usageCost), detail: '按接入点填写的单价计算', icon: Coins, tone: 'amber' },
                  { label: '今日调用', value: usage?.today.calls ?? 0, detail: '本地自然日', icon: Zap, tone: 'green' },
                ]} />
                <div className="ai-chart-card">
                  <h3>每日调用与 Tokens</h3>
                  <ResponsiveContainer width="100%" height={260}>
                    <ComposedChart data={usageChart} margin={{ top: 8, right: 16, bottom: 0, left: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,.25)" />
                      <XAxis dataKey="date" tick={{ fontSize: 12 }} />
                      <YAxis yAxisId="calls" allowDecimals={false} tick={{ fontSize: 12 }} />
                      <YAxis yAxisId="tokens" orientation="right" tick={{ fontSize: 12 }} />
                      <ChartTooltip />
                      <Legend />
                      <Bar yAxisId="calls" dataKey="calls" name="调用次数" fill="#53d6b4" radius={[4, 4, 0, 0]} />
                      <Line yAxisId="tokens" type="monotone" dataKey="tokens" name="Tokens" stroke="#5b8ff9" strokeWidth={2} dot={false} />
                    </ComposedChart>
                  </ResponsiveContainer>
                </div>
                <div className="ai-usage-grid">
                  <div className="ai-usage-card">
                    <h3>按接入点</h3>
                    {usageBuckets(usage?.by_connection)}
                  </div>
                  <div className="ai-usage-card">
                    <h3>按模型</h3>
                    {usageBuckets(usage?.by_model)}
                  </div>
                </div>
                <Alert
                  type="warning"
                  showIcon
                  className="ai-privacy-alert"
                  message="这里显示的是平台记录的调用，不是服务商余额"
                  description="OpenAI 兼容接口没有统一的余额查询方式，服务商账户余额请到各自控制台查看；页面上的花费只在填写了单价时估算。"
                />
              </Spin>
            ),
          },
          {
            key: 'events',
            label: '调用记录',
            children: (
              <Table
                rowKey="id"
                size="small"
                loading={eventsLoading}
                columns={eventColumns}
                dataSource={events}
                scroll={{ x: 1100 }}
                locale={{ emptyText: '还没有调用记录。等图像理解或标注辅助功能开始使用接入点后，这里会逐条记录用途、模型、Tokens 和耗时。' }}
                pagination={{
                  current: eventsPage,
                  pageSize: 50,
                  total: eventsTotal,
                  showSizeChanger: false,
                  onChange: (page) => setEventsPage(page),
                }}
              />
            ),
          },
          {
            key: 'help',
            label: '使用说明',
            children: (
              <div className="ai-help">
                <section className="ai-help-card"><h3>什么是接入点</h3>
                <p>接入点是一条模型服务地址，由你自行申请和付费。保存后平台能用它列出模型、测试连通性，并在后续功能里代表你发起调用。每个账号只能看到和管理自己的接入点。</p>
                </section>
                <section className="ai-help-card"><h3>三种接口类型</h3>
                <p>新建时选择服务商实际使用的协议，选错会在测试时直接报错，不会静默失败：</p>
                <ul>
                  <li><strong>OpenAI Chat Completions 兼容</strong>：<code>/v1/chat/completions</code>，鉴权 <code>Authorization: Bearer</code>。覆盖 OpenAI、DeepSeek、通义千问兼容模式、智谱、Moonshot、OpenRouter、硅基流动、自建 vLLM、Ollama。</li>
                  <li><strong>OpenAI Responses</strong>：<code>/v1/responses</code>，图片用 <code>input_image</code>，推理用 <code>reasoning.effort</code>。</li>
                  <li><strong>Anthropic Messages</strong>：<code>/v1/messages</code>，鉴权 <code>x-api-key</code> 加 <code>anthropic-version</code>，图片用 base64 的 <code>image</code> 块，推理用 <code>thinking.budget_tokens</code>。</li>
                </ul>
                <p>如果网关用的是别的鉴权头（比如 <code>api-key</code>），在「高级：自定义鉴权头」里填头名和前缀即可。</p>
                </section>
                <section className="ai-help-card"><h3>模型列表与视觉标记</h3>
                <p>点「测试」或「刷新模型」会读取服务商的 <code>/models</code> 列表。平台按模型名推断是否支持图像（例如带 vl、vision、gpt-4o、gemini 的模型），推断不一定准确，可以在「模型」里手动改「支持图像」，并把常用模型设为默认。</p>
                </section>
                <section className="ai-help-card"><h3>推理档位</h3>
                <p>不同模型的推理控制不一样，所以档位是按模型单独配置的，平台不会替你猜：</p>
                <ul>
                  <li><strong>档位（effort）</strong>：OpenAI 系，值如 minimal / low / medium / high。Chat Completions 发送 <code>reasoning_effort</code>，Responses 发送 <code>reasoning.effort</code>。</li>
                  <li><strong>预算（budget）</strong>：Anthropic 发送 <code>thinking.budget_tokens</code>（最少 1024，且会自动把 max_tokens 抬高到预算之上）；OpenAI 兼容模式下发送 <code>enable_thinking</code> + <code>thinking_budget</code>，部分网关会忽略这两个字段。</li>
                  <li>协议和模式不匹配时会直接提示，例如 Anthropic 配「档位」、Responses 配「预算」，都不会发出请求。</li>
                </ul>
                <p>每个模型可以设一个默认档位，实测和后续调用在不指定时使用它。</p>
                </section>
                <section className="ai-help-card"><h3>能力实测</h3>
                <p>「实测」会用你的 Key 真发两次请求：一句纯文本，和一张程序生成的红方块图片。结果分三种：<strong>通过</strong>（调用成功且回答符合预期）、<strong>存疑</strong>（调用成功但回答不符，回显会展示给你看）、<strong>失败</strong>（报错或空内容）。这些结果记录在接入点上并写入调用记录，代表通道可用性，不代表识别精度。</p>
                </section>
                <section className="ai-help-card"><h3>额度与用量</h3>
                <p>每个接入点可以设置每日调用上限（0 表示不限）。平台按你的时区统计今日调用次数、Tokens 和按单价估算的花费；超过上限后，后续功能会拒绝继续调用。服务商自己的余额和赠送额度无法统一读取，请到服务商控制台查看。</p>
                </section>
                <section className="ai-help-card"><h3>安全与隐私</h3>
                <p>API Key 使用服务端密钥加密保存，接口和页面都只返回尾号。接入点按账号隔离，没有管理员总览，超级管理员也无法查看他人的接入点或用量。为了安全，接口地址必须是 https 且解析到公网地址；使用本机或内网模型需要管理员在服务器上开启相应开关。</p>
                </section>
                <section className="ai-help-card"><h3>当前状态</h3>
                <p>现在可以新建、测试、实测能力、看用量。标注页的「AI 找框」尚未开放，开启后会使用这里选定的默认视觉模型和推理档位；除你主动点「实测」外，平台不会向服务商发送任何图片。</p>
                </section>
              </div>
            ),
          },
        ]}
      />

      </div>

      <Drawer
        className="ai-editor-drawer"
        title={editor.record ? '编辑接入点' : '新建接入点'}
        width="min(520px, 100vw)"
        open={editor.open}
        onClose={() => setEditor({ open: false })}
        destroyOnClose
        footer={<Space><Button onClick={() => setEditor({ open: false })}>取消</Button><Button type="primary" loading={saving} onClick={() => void saveEditor()}>保存</Button></Space>}
      >
        <Form form={form} layout="vertical" requiredMark="optional">
          <section className="ai-editor-section"><h3>接入信息</h3>
          <Form.Item label="名称" name="name" rules={[{ required: true, message: '请填写接入点名称' }]}>
            <Input placeholder="例如：我的通义千问" maxLength={120} />
          </Form.Item>
          <Form.Item label="快速填入服务商">
            <Select
              placeholder="选择后自动填入接口地址和接口类型"
              options={providerPresets.map((item) => ({ label: item.label, value: item.label }))}
              onChange={(label) => {
                const preset = providerPresets.find((item) => item.label === label)
                if (!preset) return
                form.setFieldValue('base_url', preset.value)
                if (preset.style) form.setFieldValue('api_style', preset.style)
                if (!form.getFieldValue('name')) form.setFieldValue('name', preset.label)
              }}
            />
          </Form.Item>
          <Form.Item
            label="接口类型"
            name="api_style"
            rules={[{ required: true, message: '请选择接口类型' }]}
            extra={apiStyleOptions.find((item) => item.value === apiStyleValue)?.hint}
          >
            <Select options={apiStyleOptions.map(({ label, value }) => ({ label, value }))} />
          </Form.Item>
          <Form.Item
            label="接口地址"
            name="base_url"
            rules={[{ required: true, message: '请填写接口地址' }]}
            extra="填到 /v1 这一级，不要带 /models、/chat/completions 或 /messages。"
          >
            <Input placeholder="https://api.openai.com/v1" />
          </Form.Item>
          <Form.Item
            label="API Key"
            name="api_key"
            rules={editor.record ? [] : [{ required: true, message: '请填写 API Key' }]}
            extra={editor.record ? `已保存尾号 ${editor.record.api_key_last4 || '****'}，留空则不修改。` : '加密保存，保存后只显示尾号。'}
          >
            <Input.Password placeholder={editor.record ? '留空则保持原 Key' : 'sk-...'} autoComplete="new-password" />
          </Form.Item>
          </section>
          <section className="ai-editor-section"><h3>鉴权与安全</h3>
          <Collapse
            ghost
            size="small"
            className="ai-advanced-auth"
            items={[{
              key: 'auth',
              label: '高级：自定义鉴权头（网关不认 Bearer 时用）',
              children: (
                <>
                  <Form.Item
                    label="鉴权头名称"
                    name="auth_header"
                    extra="留空按接口类型：Chat/Responses 用 Authorization，Anthropic 用 x-api-key。例如填 api-key。"
                  >
                    <Input placeholder="留空跟随接口类型" maxLength={64} />
                  </Form.Item>
                  <Form.Item name="auth_no_prefix" valuePropName="checked" style={{ marginBottom: 8 }}>
                    <Checkbox>该鉴权头直接放 Key，不加任何前缀</Checkbox>
                  </Form.Item>
                  <Form.Item
                    noStyle
                    shouldUpdate={(prev, next) => prev.auth_no_prefix !== next.auth_no_prefix}
                  >
                    {({ getFieldValue }) => (
                      <Form.Item
                        label="值前缀"
                        name="auth_prefix"
                        extra="留空按接口类型：Chat/Responses 是「Bearer 」（带空格），Anthropic 是空。"
                      >
                        <Input placeholder="例如 Bearer " maxLength={64} disabled={Boolean(getFieldValue('auth_no_prefix'))} />
                      </Form.Item>
                    )}
                  </Form.Item>
                </>
              ),
            }]}
          />
          </section>
          <section className="ai-editor-section"><h3>额度与价格</h3>
          <div className="ai-editor-fields">
            <Form.Item label="每日调用上限" name="daily_call_limit" extra="0 表示不限">
              <InputNumber min={0} max={100000} precision={0} style={{ width: '100%' }} />
            </Form.Item>
            <Form.Item label="币种" name="currency">
              <Input maxLength={8} />
            </Form.Item>
          </div>
          <div className="ai-editor-fields">
            <Form.Item label="输入单价" name="input_price_per_million" extra="每百万 tokens，可留空">
              <InputNumber min={0} precision={4} style={{ width: '100%' }} placeholder="例如 2" />
            </Form.Item>
            <Form.Item label="输出单价" name="output_price_per_million" extra="每百万 tokens，可留空">
              <InputNumber min={0} precision={4} style={{ width: '100%' }} placeholder="例如 8" />
            </Form.Item>
          </div>
          </section>
          <Alert
            type="warning"
            showIcon
            message="保存后，平台会用这个 Key 访问该地址"
            description="Key 只保存在本平台服务器，不会写进前端代码或日志；如需更换，随时在这里重新填写。"
          />
        </Form>
      </Drawer>

      <Modal
        className="ai-dialog ai-models-dialog"
        title={modelsState.record ? `模型清单 · ${modelsState.record.name}` : '模型清单'}
        open={modelsState.open}
        width={1000}
        onCancel={() => setModelsState((state) => ({ ...state, open: false }))}
        onOk={() => void saveModels()}
        okText="保存"
        confirmLoading={saving}
      >
        <Space direction="vertical" size={12} style={{ width: '100%' }}>
          <Space wrap>
            <Input.Search
              placeholder="搜索模型 ID"
              allowClear
              value={modelsState.search}
              onChange={(event) => setModelsState((state) => ({ ...state, search: event.target.value }))}
              style={{ width: 280 }}
            />
            <Button
              icon={<RefreshCw size={14} />}
              loading={busyId === modelsState.record?.id}
              onClick={() => modelsState.record && void refreshModels(modelsState.record)}
            >
              从服务商刷新
            </Button>
            <Tag>{modelsState.models.length} 个模型 · {modelsState.models.filter((item) => item.vision).length} 个视觉</Tag>
          </Space>
          <Table
            rowKey="id"
            size="small"
            columns={modelColumns}
            dataSource={filteredModels}
            pagination={{ pageSize: 20, hideOnSinglePage: true }}
            scroll={{ y: 380, x: 800 }}
            locale={{ emptyText: '还没有模型。先点「测试」或「从服务商刷新」读取模型列表。' }}
          />
        </Space>
      </Modal>

      <Modal
        className="ai-dialog ai-probe-dialog"
        title={probe.record ? `实测能力 · ${probe.record.name}` : '实测能力'}
        open={probe.open}
        width={680}
        onCancel={() => setProbe((state) => ({ ...state, open: false }))}
        footer={(
          <Space>
            <Button onClick={() => setProbe((state) => ({ ...state, open: false }))}>关闭</Button>
            <Button type="primary" loading={probe.running} disabled={!probe.model || probe.checks.length === 0} onClick={() => void runProbe()}>
              开始实测
            </Button>
          </Space>
        )}
      >
        <Space direction="vertical" size={14} style={{ width: '100%' }}>
          <Alert
            type="warning"
            showIcon
            message="实测会用你的 Key 发出真实请求，按服务商价格计费"
            description="文本检测发一句短问；视觉检测发一张程序生成的红方块图片，请模型说出颜色。结果只证明这条通道能用，不代表识别精度。"
          />
          <div>
            <div className="ai-field-label">模型</div>
            <Select
              style={{ width: '100%' }}
              value={probe.model || undefined}
              placeholder="选择一个模型"
              onChange={(value: string) => {
                const reasoning = probe.record?.models.find((item) => item.id === value)?.reasoning
                setProbe((state) => ({
                  ...state,
                  model: value,
                  level: reasoning && reasoning.mode !== 'none' ? reasoning.default : null,
                  results: null,
                }))
              }}
              options={(probe.record?.models ?? []).map((item) => ({ label: item.id, value: item.id }))}
            />
          </div>
          {probeLevelOptions.length > 0 && (
            <div>
              <div className="ai-field-label">推理档位（可选）</div>
              <Select
                style={{ width: '100%' }}
                allowClear
                value={probe.level ?? undefined}
                placeholder="使用模型默认档位"
                onChange={(value: string | undefined) => setProbe((state) => ({ ...state, level: value ?? null }))}
                options={probeLevelOptions.map((level) => ({ label: level, value: level }))}
              />
            </div>
          )}
          <div>
            <div className="ai-field-label">检测项</div>
            <Checkbox.Group
              value={probe.checks}
              onChange={(values) => setProbe((state) => ({ ...state, checks: values as Array<'text' | 'vision'> }))}
              options={[{ label: '文本', value: 'text' }, { label: '视觉（发图片）', value: 'vision' }]}
            />
          </div>
          {probe.results && (
            <div className="ai-probe-results">
              {(['text', 'vision'] as const).filter((key) => probe.results?.[key]).map((key) => {
                const info = probe.results![key]
                const tone = info.status === 'ok' ? 'success' : info.status === 'uncertain' ? 'warning' : 'error'
                return (
                  <div key={key} className="ai-probe-row">
                    <Tag color={tone}>{key === 'text' ? '文本' : '视觉'} · {info.status === 'ok' ? '通过' : info.status === 'uncertain' ? '存疑' : '失败'}</Tag>
                    <div>
                      <div>{info.message}</div>
                      <small>
                        {[info.model, info.level ? `推理档 ${info.level}` : null, info.latency_ms != null ? `${info.latency_ms} ms` : null]
                          .filter(Boolean).join(' · ')}
                      </small>
                      {info.sample && <div className="ai-probe-sample">回显：{info.sample}</div>}
                    </div>
                  </div>
                )
              })}
            </div>
          )}
        </Space>
      </Modal>
    </>
  )
}
