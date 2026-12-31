import { formatBeijingDateTime } from '../../time'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Alert, Button, Checkbox, Dropdown, Empty, Form, Input, message, Modal, Pagination, Progress, Segmented, Select, Slider, Spin, Table, Tabs, Tag, Tooltip, Upload as AntUpload } from 'antd'
import type { ColumnsType } from 'antd/es/table'
import { FileImage, Plus, Play, RefreshCw, Square, Trash2, Upload } from 'lucide-react'

import { api } from '../../api'
import type { ImportedModelApiResponse, InferenceRunApiResponse, ThresholdRecommendationApiResponse } from '../../api'
import { MobileRecordCard } from '../../components/mobile/MobileRecordCard'
import { PageHeader } from '../../components/platform/PageHeader'
import { platformRepository } from '../../platform/repository'
import { mapInference } from '../../platform/apiPlatformRepository'
import { includeInferenceItemsForPreview } from './inferencePresentation'
import type { InferenceMode, InferenceRun, ModelArtifact, TaskType } from '../../platform/types'
import { startAdaptivePolling } from '../../polling'
import { useMobileViewport } from '../../responsive/useMobileViewport'
import { InferencePreviewContent } from './InferencePreviewContent'
import { createPreviewRequestTracker } from './inferencePreviewState'
import { InferenceSourcePicker } from './InferenceSourcePicker'
import { InferenceBulkActions } from './InferenceBulkActions'
import { MiningButton } from './HardExampleActions'
import { hardExampleSourceId } from './hardExampleLinks'
import { inferMode, modeLabel, sourceSummary } from './inferenceFiles'
import {
  formatRunDuration,
  canSelectInference,
  inferenceActionText,
  submitInferenceBatch,
  historyStatusParam,
  inferenceModelStatusLabel,
  inferenceStatusLabel,
  selectInitialInferenceModel,
} from './inferencePresentation'
import type { HistoryStatusFilter } from './inferencePresentation'

const MODEL_CACHE_TTL_MS = 30_000
const HISTORY_PAGE_SIZE = 10
let modelCache: { at: number; registered: ModelArtifact[]; uploads: ImportedModelApiResponse[] } | undefined

const statusColors: Record<string, string> = {
  queued: 'gold', running: 'processing', completed: 'success', failed: 'error', cancelled: 'default', interrupted: 'warning',
}

const formatTime = (value: string) => formatBeijingDateTime(value)

export default function InferencePage() {
  const isMobile = useMobileViewport()
  const [sourceKind, setSourceKind] = useState<'published' | 'candidate' | 'imported'>('published')
  const [task, setTask] = useState<TaskType>('detect')
  const [allModels, setAllModels] = useState<ModelArtifact[]>([])
  const [importedModels, setImportedModels] = useState<ImportedModelApiResponse[]>([])
  const [modelsLoading, setModelsLoading] = useState(true)
  const [modelFile, setModelFile] = useState<File | undefined>(undefined)
  const [importOpen, setImportOpen] = useState(false)
  const [importing, setImporting] = useState(false)
  const [running, setRunning] = useState(false)
  const [workspaceTab, setWorkspaceTab] = useState('result')
  const [run, setRun] = useState<InferenceRun>()
  const [historyRows, setHistoryRows] = useState<InferenceRunApiResponse[]>([])
  const [historyTotal, setHistoryTotal] = useState(0)
  const [historyPage, setHistoryPage] = useState(1)
  const [historyStatus, setHistoryStatus] = useState<HistoryStatusFilter>('all')
  const [historyMode, setHistoryMode] = useState<'all' | InferenceMode>('all')
  const [selectedIds, setSelectedIds] = useState<string[]>([])
  const [historyLoading, setHistoryLoading] = useState(true)
  const [historyReloadKey, setHistoryReloadKey] = useState(0)
  const [detailLoading, setDetailLoading] = useState(false)
  const [detailError, setDetailError] = useState<string>()
  const previewRequests = useRef(createPreviewRequestTracker())
  const retryTarget = useRef<{ id: string; mode: InferenceMode; status: string } | null>(null)
  useEffect(() => () => previewRequests.current.invalidate(), [])
  const [sourceFiles, setSourceFiles] = useState<File[]>([])
  const mode = inferMode(sourceFiles)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [showStructuredMasks, setShowStructuredMasks] = useState(false)
  const [recommendation, setRecommendation] = useState<ThresholdRecommendationApiResponse | null>(null)
  const [form] = Form.useForm()
  const [importForm] = Form.useForm()
  const confidence = Form.useWatch('confidence', form) ?? 0.25
  const modelId = Form.useWatch('modelId', form) as string | undefined
  const models = allModels.filter((model) => model.task === task && (sourceKind === 'published' ? model.status === 'published' : ['candidate', 'blocked'].includes(model.status)))
  const imported = importedModels.filter((model) => model.task_type === task)
  // 模型清单只请求一次：已发布模型从同一份结果里筛，不再重复打 /model-versions。
  // 30 秒内重进页面先用上次的清单（远端在新加坡，一次往返约 0.4 秒），后台再刷新。
  const reloadModels = (options: { force?: boolean } = {}) => {
    const cached = modelCache
    if (cached) {
      setAllModels(cached.registered)
      setImportedModels(cached.uploads)
      setModelsLoading(false)
      if (!options.force && Date.now() - cached.at < MODEL_CACHE_TTL_MS) return Promise.resolve(cached.registered)
    } else {
      setModelsLoading(true)
    }
    return Promise.all([platformRepository.listModels({}), api.listImportedModels()])
      .then(([registered, uploads]) => {
        modelCache = { at: Date.now(), registered, uploads }
        setAllModels(registered)
        setImportedModels(uploads)
        return registered
      })
      .finally(() => setModelsLoading(false))
  }
  useEffect(() => {
    void reloadModels()
      .then((registered) => {
        const selection = selectInitialInferenceModel(registered.filter((model) => model.status === 'published'), 'detect')
        setTask(selection.task)
        form.setFieldValue('modelId', selection.modelId)
      })
      .catch((error) => message.error(error.message))
  }, [form])

  // 历史分页：每页 10 条，翻页只取一页；筛选条件变化时回到第 1 页。
  useEffect(() => {
    let cancelled = false
    setHistoryLoading(true)
    api.listInferenceRunsPage({
      page: historyPage,
      page_size: HISTORY_PAGE_SIZE,
      archived: historyStatus === 'archived',
      status: historyStatusParam(historyStatus),
      mode: historyMode === 'all' ? undefined : historyMode,
    })
      .then((data) => {
        if (cancelled) return
        setHistoryRows(data.items)
        setHistoryTotal(data.total)
      })
      .catch((error) => {
        if (!cancelled) message.error(error instanceof Error ? error.message : '推理历史加载失败')
      })
      .finally(() => { if (!cancelled) setHistoryLoading(false) })
    return () => { cancelled = true }
  }, [historyPage, historyStatus, historyMode, historyReloadKey])

  // 阈值推荐只对已登记的模型版本有效；导入的测试模型没有验证集，不查。
  useEffect(() => {
    if (!modelId || sourceKind === 'imported') { setRecommendation(null); return }
    let cancelled = false
    api.getThresholdRecommendation(modelId)
      .then((data) => { if (!cancelled) setRecommendation(data) })
      .catch(() => { if (!cancelled) setRecommendation(null) })
    return () => { cancelled = true }
  }, [modelId, sourceKind])

  const reloadHistory = useCallback(() => setHistoryReloadKey((key) => key + 1), [])

  const activeRunIds = historyRows
    .filter((item) => ['queued', 'running'].includes(item.status))
    .map((item) => item.id)
    .sort()
    .join(',')
  useEffect(() => {
    const ids = activeRunIds ? activeRunIds.split(',') : []
    if (!ids.length) return
    return startAdaptivePolling(async (signal) => {
      const refreshed = await Promise.all(ids.map((id) => api.refreshInferenceRun(id, signal)))
      const byId = new Map(refreshed.map((item) => [item.id, item]))
      setHistoryRows((current) => current.map((item) => byId.get(item.id) ?? item))
      setRun((current) => {
        if (!current) return current
        const next = byId.get(current.id)
        return next ? mapInference(next) : current
      })
    }, {
      foregroundMs: 1500,
      backgroundMs: 15000,
      onError: (error) => message.error(error instanceof Error ? error.message : '刷新推理进度失败'),
    })
  }, [activeRunIds])

  const execute = async () => {
    try {
      const values = await form.validateFields()
      if (!sourceFiles.length) return message.warning(mode === 'video' ? '请选择一个视频文件' : '请选择图片文件')
      const requestId = previewRequests.current.start()
      setDetailLoading(false); setDetailError(undefined); retryTarget.current = null
      setWorkspaceTab('result')
      setRunning(true); setRun(undefined)
      setUploadProgress(0)
      const response = await api.uploadInferenceRun(sourceKind === 'imported'
        ? { imported_model_id: values.modelId, mode, runtime: values.runtime, confidence: values.confidence }
        : { model_version_id: values.modelId, mode, runtime: values.runtime, confidence: values.confidence }, sourceFiles, setUploadProgress)
      const next = { ...mapInference(response), task }
      if (previewRequests.current.isCurrent(requestId)) setRun(next)
      setSourceFiles([])
      // 新记录排在最前：回到第 1 页并清掉筛选，否则用户会以为记录没生成。
      if (historyPage !== 1 || historyStatus !== 'all' || historyMode !== 'all') {
        setHistoryStatus('all'); setHistoryMode('all'); setSelectedIds([]); setHistoryPage(1)
      }
      reloadHistory()
      next.status === 'completed' ? message.success('推理完成') : message.info('推理任务已提交到后台')
    } catch (error) {
      message.error(error instanceof Error ? error.message : '推理请求失败')
    } finally { setRunning(false); setUploadProgress(0) }
  }

  const applyHistoryAction = (ids: string[], action: 'archive' | 'unarchive' | 'delete') => Modal.confirm({
    title: action === 'archive' ? '归档推理记录？' : action === 'unarchive' ? '取消归档？' : '删除推理记录？',
    content: inferenceActionText(action, ids.length),
    okButtonProps: { danger: action === 'delete' },
    okText: action === 'delete' ? '永久删除' : '确认',
    onOk: async () => {
      try {
        const result = await submitInferenceBatch(api, ids, action)
        if (action === 'delete' && retryTarget.current && result.results.some((item) => item.id === retryTarget.current?.id && item.ok)) {
          previewRequests.current.invalidate(); retryTarget.current = null; setDetailLoading(false); setDetailError(undefined)
        }
        if (action === 'delete' && run && result.results.some((item) => item.id === run.id && item.ok)) setRun(undefined)
        const problems = result.results.filter((item) => !item.ok).map((item) => `${item.id}: ${item.error ?? '未知原因'}`)
        const text = `成功 ${result.succeeded} 条，跳过/失败 ${result.skipped + result.failed} 条${problems.length ? `：${problems.join('；')}` : ''}`
        if (problems.length) message.warning(text, 8); else message.success(text)
        setSelectedIds([])
        const nextPage = Math.min(historyPage, Math.max(1, Math.ceil((historyTotal - result.succeeded) / HISTORY_PAGE_SIZE)))
        if (nextPage !== historyPage) setHistoryPage(nextPage)
        else reloadHistory()
      } catch (error) {
        message.error(error instanceof Error ? error.message : '操作推理历史失败')
        throw error
      }
    },
  })

  // 历史列表只带摘要（结果可能上百 MB），打开某条记录时再单独拉完整结果。
  // 视频的逐帧明细不下发，只要帧数/目标数和标注视频。
  const openRun = async (item: { id: string; mode: InferenceMode; status: string }) => {
    const requestId = previewRequests.current.start()
    retryTarget.current = item
    setWorkspaceTab('result')
    setDetailError(undefined)
    setRun((current) => current?.id === item.id ? current : undefined)
    if (item.status !== 'completed' && !(item.mode === 'mixed' && item.status === 'failed')) {
      setDetailLoading(false)
      const row = historyRows.find((candidate) => candidate.id === item.id)
      if (row) setRun(mapInference(row))
      return
    }
    setDetailLoading(true)
    try {
      const detail = await api.getInferenceRun(item.id, includeInferenceItemsForPreview(item.mode))
      if (previewRequests.current.isCurrent(requestId)) setRun(mapInference(detail))
    } catch (error) {
      if (!previewRequests.current.isCurrent(requestId)) return
      const text = error instanceof Error ? error.message : '推理结果读取失败'
      setDetailError(text)
      message.error(text)
    } finally { if (previewRequests.current.isCurrent(requestId)) setDetailLoading(false) }
  }

  useEffect(() => {
    const id = hardExampleSourceId('inference', window.location.search)
    if (!id) return
    const requestId = previewRequests.current.start()
    setWorkspaceTab('result'); setDetailLoading(true); setDetailError(undefined)
    api.getInferenceRun(id, false).then(async (summary) => summary.mode === 'mixed' ? summary : api.getInferenceRun(id, true)).then((detail) => {
      if (!previewRequests.current.isCurrent(requestId)) return
      retryTarget.current = { id: detail.id, mode: detail.mode, status: detail.status }
      setRun(mapInference(detail))
    }).catch((error) => {
      if (previewRequests.current.isCurrent(requestId)) setDetailError(error instanceof Error ? error.message : '推理结果读取失败')
    }).finally(() => { if (previewRequests.current.isCurrent(requestId)) setDetailLoading(false) })
  }, [])

  const cancel = async (item: { id: string; mode: InferenceMode; status: string }) => {
    try {
      const next = mapInference(await api.cancelInferenceRun(item.id))
      if (run?.id === item.id) setRun(next)
      reloadHistory()
      message.info('已请求取消推理')
    } catch (error) { message.error(error instanceof Error ? error.message : '取消推理失败') }
  }

  const changeTask = (nextTask: TaskType) => {
    setTask(nextTask)
    const next = sourceKind === 'imported'
      ? importedModels.find((item) => item.task_type === nextTask)
      : allModels.find((item) => item.task === nextTask && (sourceKind === 'published' ? item.status === 'published' : ['candidate', 'blocked'].includes(item.status)))
    form.setFieldsValue({ modelId: next?.id, runtime: sourceKind === 'imported' && next && 'artifact_format' in next ? next.artifact_format : 'pt' })
  }

  const changeSourceKind = (kind: 'published' | 'candidate' | 'imported') => {
    setSourceKind(kind)
    const next = kind === 'imported' ? importedModels.find((item) => item.task_type === task) : allModels.find((item) => item.task === task && (kind === 'published' ? item.status === 'published' : ['candidate', 'blocked'].includes(item.status)))
    form.setFieldsValue({ modelId: next?.id, runtime: kind === 'imported' && next && 'artifact_format' in next ? next.artifact_format : 'pt' })
  }

  const importModel = async () => {
    const values = await importForm.validateFields()
    const name = String(values.name ?? '').trim()
    if (!modelFile) return message.warning('请选择 .pt 或 .onnx 文件')
    if (task !== 'detect' && task !== 'segment') return message.warning('当前仅支持检测和分割模型')
    try { setImporting(true); const created = await api.uploadImportedModel({ name, task_type: task, class_names: [] }, modelFile); await reloadModels({ force: true }); setSourceKind('imported'); form.setFieldsValue({ modelId: created.id, runtime: created.artifact_format }); setImportOpen(false); setModelFile(undefined); importForm.resetFields(); message.success('测试模型已导入并自动选中') }
    catch (error) { message.error(error instanceof Error ? error.message : '模型导入失败') } finally { setImporting(false) }
  }

  const columns: ColumnsType<InferenceRunApiResponse> = useMemo(() => [
    {
      title: '记录',
      key: 'record',
      width: 190,
      render: (_, row) => (
        <div className="table-primary">
          <strong>{modeLabel(row.mode, row.sources)} · {row.runtime.toUpperCase()}</strong>
          <span>{formatTime(row.created_at)}</span>
        </div>
      ),
    },
    {
      title: '素材',
      key: 'sources',
      render: (_, row) => (
        <div className="table-primary">
          <strong>{sourceSummary(row.sources)}</strong>
          <small title={row.sources.join('\n')}>{row.sources[0] ?? '—'}</small>
        </div>
      ),
    },
    { title: '置信度', key: 'confidence', width: 86, render: (_, row) => row.confidence.toFixed(2) },
    {
      title: '状态',
      key: 'status',
      width: 170,
      render: (_, row) => (
        <div className="inference-history-status">
          <Tag color={statusColors[row.status] ?? 'default'}>{inferenceStatusLabel(row.status)}</Tag>
          {['queued', 'running'].includes(row.status) && (
            <span className="inference-history-progress">
              <Progress percent={row.progress} size="small" showInfo={false} />
              <small>{row.message || `${row.progress}%`}</small>
            </span>
          )}
        </div>
      ),
    },
    { title: '耗时', key: 'duration', width: 92, render: (_, row) => formatRunDuration(row.created_at, row.finished_at) },
    {
      title: '操作',
      key: 'actions',
      width: 260,
      render: (_, row) => (
        <div className="inference-history-actions">
          <Button size="small" onClick={() => void openRun(row)}>查看</Button>
          {row.status === 'completed' && <MiningButton runId={row.id} />}
          {['queued', 'running'].includes(row.status)
            ? <Button size="small" danger icon={<Square size={12} />} onClick={() => void cancel(row)}>取消</Button>
            : <Dropdown
                trigger={['click']}
                menu={{
                  items: [
                    { key: historyStatus === 'archived' ? 'unarchive' : 'archive', label: historyStatus === 'archived' ? '取消归档' : '归档' },
                    { key: 'delete', label: '删除', danger: true },
                  ],
                  onClick: ({ key }) => applyHistoryAction([row.id], key as 'archive' | 'unarchive' | 'delete'),
                }}
              >
                <Button size="small" danger icon={<Trash2 size={13} />} aria-label="删除推理记录" />
              </Dropdown>}
        </div>
      ),
    },
  ], [historyRows, historyPage, historyTotal, historyStatus, run])

  const historyPanel = (
    <section className="platform-panel inference-history">
      <div className="platform-panel-heading">
        <div>
          <h3>推理历史</h3>
          <p>{historyTotal > 0 ? `共 ${historyTotal} 条，每页 ${HISTORY_PAGE_SIZE} 条` : '已持久化的图片、批量图片和视频推理记录'}</p>
        </div>
        <div className="inference-history-toolbar">
          <Segmented
            value={historyStatus}
            onChange={(value) => { setHistoryStatus(value as HistoryStatusFilter); setSelectedIds([]); setHistoryPage(1) }}
            options={[
              { value: 'all', label: '全部' },
              { value: 'active', label: '进行中' },
              { value: 'completed', label: '已完成' },
              { value: 'finished', label: '失败/取消' },
              { value: 'archived', label: '已归档' },
            ]}
          />
          <Select
            value={historyMode}
            onChange={(value) => { setHistoryMode(value); setSelectedIds([]); setHistoryPage(1) }}
            style={{ width: 118 }}
            options={[
              { value: 'all', label: '全部类型' },
              { value: 'image', label: '单张图片' },
              { value: 'batch', label: '批量图片' },
              { value: 'video', label: '视频' },
              { value: 'mixed', label: '混合 / 视频批量' },
            ]}
          />
          <Tooltip title="刷新历史">
            <Button icon={<RefreshCw size={15} />} onClick={reloadHistory} />
          </Tooltip>
        </div>
      </div>
      <InferenceBulkActions count={selectedIds.length} archived={historyStatus === 'archived'} onAction={(action) => applyHistoryAction(selectedIds, action)} onClear={() => setSelectedIds([])} />
      {isMobile
        ? <div className="mobile-record-list">
            {historyLoading && !historyRows.length
              ? <Spin />
              : historyRows.length === 0
                ? <Empty description="暂无推理历史" />
                : historyRows.map((row) => (
                    <MobileRecordCard
                      key={row.id}
                      title={`${modeLabel(row.mode, row.sources)} · ${row.runtime.toUpperCase()}`}
                      subtitle={formatTime(row.created_at)}
                      status={<Tag color={statusColors[row.status] ?? 'default'}>{inferenceStatusLabel(row.status)}</Tag>}
                      metadata={[['素材', sourceSummary(row.sources)], ['置信度', row.confidence.toFixed(2)], ['耗时', formatRunDuration(row.created_at, row.finished_at)]]}
                      metric={row.id.slice(0, 8)}
                      onClick={() => void openRun(row)}
                      actions={['queued', 'running'].includes(row.status)
                        ? <Button size="small" danger onClick={() => void cancel(row)}>取消</Button>
                        : <><Checkbox checked={selectedIds.includes(row.id)} onChange={(event) => setSelectedIds((ids) => event.target.checked ? [...ids, row.id] : ids.filter((id) => id !== row.id))}>选择</Checkbox>{row.status === 'completed' && <MiningButton runId={row.id} />}<Button size="small" onClick={() => applyHistoryAction([row.id], historyStatus === 'archived' ? 'unarchive' : 'archive')}>{historyStatus === 'archived' ? '取消归档' : '归档'}</Button><Button size="small" danger icon={<Trash2 size={13} />} onClick={() => applyHistoryAction([row.id], 'delete')}>删除</Button></>}
                    />
                  ))}
          </div>
        : <Table
            rowKey="id"
            size="middle"
            loading={historyLoading}
            columns={columns}
            dataSource={historyRows}
            rowSelection={{ selectedRowKeys: selectedIds, onChange: (keys) => setSelectedIds(keys.map(String)), getCheckboxProps: (row) => ({ disabled: !canSelectInference(row.status) }) }}
            pagination={false}
            locale={{ emptyText: '暂无推理历史' }}
          />}
      {historyTotal > HISTORY_PAGE_SIZE && (
        <div className="inference-history-foot">
          <Pagination
            simple={isMobile}
            current={historyPage}
            pageSize={HISTORY_PAGE_SIZE}
            total={historyTotal}
            showSizeChanger={false}
            onChange={(page) => { setSelectedIds([]); setHistoryPage(page) }}
            showTotal={isMobile ? undefined : (total) => `共 ${total} 条`}
          />
        </div>
      )}
    </section>
  )

  return <div className="platform-stack inference-page">
    <PageHeader
      title="推理工作台"
      description="可使用已发布模型，也可临时验证候选模型或已导入的 PT/ONNX 文件。"
      actions={<Button icon={<RefreshCw size={15} />} onClick={() => { reloadHistory(); void reloadModels({ force: true }) }}>刷新</Button>}
    />
    <section className="inference-workspace">
      <div className="platform-panel inference-controls">
        <Form form={form} layout="vertical" initialValues={{ confidence: 0.25, runtime: 'pt' }}>
          <section className="inference-control-section">
            <div className="inference-control-heading"><strong>模型</strong><span>来源、任务类型与权重</span></div>
            <Form.Item label="模型来源"><Segmented block value={sourceKind} onChange={(value) => changeSourceKind(value as typeof sourceKind)} options={[{ value: 'published', label: '已发布' }, { value: 'candidate', label: '候选 / 阻断' }, { value: 'imported', label: '导入模型' }]} /></Form.Item>
            {sourceKind !== 'published' && <Alert className="inference-test-notice" showIcon type="warning" message="测试模型：结果仅用于验证，不代表正式发布结论。" />}
            <Form.Item label="任务类型"><Segmented block value={task} onChange={(value) => changeTask(value as TaskType)} options={[{ value: 'detect', label: '目标检测' }, { value: 'segment', label: '实例分割' }]} /></Form.Item>
            <div className="inference-model-picker-row">
              <Form.Item name="modelId" label={sourceKind === 'published' ? '已发布模型' : sourceKind === 'candidate' ? '候选或阻断模型' : '已导入测试模型'} rules={[{ required: true, message: '请选择模型' }]}>
                <Select
                  loading={modelsLoading}
                  placeholder={modelsLoading ? '正在读取模型清单…' : '选择一个模型'}
                  onChange={(id) => { const item = importedModels.find((model) => model.id === id); if (item) form.setFieldValue('runtime', item.artifact_format) }}
                  options={(sourceKind === 'imported' ? imported.map((model) => ({ value: model.id, label: `${model.name} · ${model.artifact_format.toUpperCase()}` })) : models.map((model) => ({ value: model.id, label: `${model.name} v${model.version} · ${inferenceModelStatusLabel(model.status)}` })))}
                />
              </Form.Item>
              {sourceKind === 'imported' && <Button icon={<Plus size={15} />} onClick={() => setImportOpen(true)}>导入新模型</Button>}
            </div>
          </section>

          <section className="inference-control-section">
            <div className="inference-control-heading"><strong>参数</strong><span>PT 使用 CUDA，ONNX 使用 CPU</span></div>
            <Form.Item name="runtime" label="推理制品" rules={[{ required: true }]}><Segmented block options={[{ label: 'PyTorch / CUDA', value: 'pt' }, { label: 'ONNX / CPU', value: 'onnx' }]} /></Form.Item>
            <div className="inference-confidence-heading"><div><strong>置信度阈值</strong><span>低阈值偏召回，高阈值偏精确</span></div><output className="inference-confidence-value">{Number(confidence).toFixed(2)}</output></div>
            <Form.Item name="confidence"><Slider min={0.05} max={0.95} step={0.05} marks={{ 0.05: '低', 0.5: '平衡', 0.95: '高' }} /></Form.Item>
            {recommendation?.available && recommendation.best
              ? <div className="inference-threshold-hint">
                  <span>验证集推荐 {recommendation.best.threshold.toFixed(2)}（F1 {recommendation.best.f1.toFixed(3)}）</span>
                  <Button size="small" type="link" onClick={() => form.setFieldValue('confidence', recommendation.best!.threshold)}>用推荐值</Button>
                </div>
              : <div className="inference-threshold-hint is-muted"><span>还没有该模型的阈值推荐，默认 0.25 没有数据依据。</span></div>}
          </section>

          <section className="inference-control-section">
            <div className="inference-control-heading"><strong>素材</strong><span className="inference-file-summary">{sourceFiles.length} 个</span></div>
            <InferenceSourcePicker files={sourceFiles} onChange={setSourceFiles} disabled={running} />
            {running && uploadProgress > 0 && uploadProgress < 100 && <Progress percent={uploadProgress} size="small" style={{ marginTop: 12 }} />}
          </section>

          <div className="inference-submit-bar">
            {!sourceFiles.length && <small>请选择至少一个有效素材后开始推理。</small>}
            <Button block type="primary" icon={<Play size={16} />} loading={running} disabled={!sourceFiles.length || (sourceKind === 'imported' ? !imported.length : !models.length)} onClick={() => void execute()}>开始推理</Button>
          </div>
        </Form>
      </div>

      <div className="inference-output">
      <Tabs className="inference-output-tabs" activeKey={workspaceTab} onChange={setWorkspaceTab} items={[
        { key: 'result', label: '结果预览', children: <div className="platform-panel inference-preview">
        <div className="platform-panel-heading">
          <div><h3>结果预览</h3><p>检测明细与标注媒体来自独立推理 Runner</p></div>
          {run && <span className="inference-preview-status">
            <Tag color={statusColors[run.status] ?? 'default'}>{inferenceStatusLabel(run.status)}</Tag>
            {['queued', 'running'].includes(run.status) && <Button danger size="small" icon={<Square size={13} />} onClick={() => void cancel(run)}>取消</Button>}
          </span>}
        </div>
        <InferencePreviewContent loading={detailLoading} error={detailError} running={running} run={run} onRetry={() => { if (retryTarget.current) void openRun(retryTarget.current) }} showStructuredMasks={showStructuredMasks} onStructuredMasksChange={setShowStructuredMasks} />
      </div> },
        { key: 'history', label: '推理历史', children: historyPanel },
      ]} />
      </div>
    </section>

    <Modal className="inference-import-modal" title="导入新模型" open={importOpen} okText="上传并纳入测试" cancelText="取消" confirmLoading={importing} okButtonProps={{ disabled: !modelFile }} onOk={() => void importModel()} onCancel={() => { if (!importing) setImportOpen(false) }} destroyOnHidden>
      <p className="inference-import-hint">导入当前 {task.toUpperCase()} 任务使用的 .pt 或 .onnx 模型。导入成功后将自动选中。</p>
      <Form form={importForm} layout="vertical" preserve={false}>
        <Form.Item name="name" label="模型名称" rules={[{ required: true, whitespace: true, message: '请输入模型名称' }]}><Input placeholder="例如：机场设备分割 v2" /></Form.Item>
        <Form.Item label="模型文件" required><AntUpload accept=".pt,.onnx" maxCount={1} beforeUpload={(file) => { setModelFile(file); return false }} onRemove={() => { setModelFile(undefined); return true }} fileList={modelFile ? [modelFile as any] : []}><Button icon={<Upload size={15} />}>选择 .pt / .onnx</Button></AntUpload></Form.Item>
      </Form>
    </Modal>
  </div>
}
