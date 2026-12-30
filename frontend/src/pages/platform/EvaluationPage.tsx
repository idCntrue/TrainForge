import { formatBeijingDateTime } from '../../time'
import { useCallback, useEffect, useState } from 'react'
import {
  Alert,
  Button,
  Checkbox,
  Descriptions,
  Empty,
  Form,
  InputNumber,
  message,
  Segmented,
  Select,
  Slider,
  Spin,
  Statistic,
  Table,
  Tabs,
  Tag,
} from 'antd'
import type { ColumnsType } from 'antd/es/table'
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { ClipboardCheck, Play, RefreshCw, ShieldAlert } from 'lucide-react'

import { api, imageImportFailures } from '../../api'
import { showImageImportFailures } from '../../components/ImageImportFailures'
import type {
  CreateEvaluationRunApiRequest,
  EvaluationErrorImage,
  EvaluationErrorReport,
  EvaluationRunApiResponse,
  FalseAlarmFrame,
  FalseAlarmResult,
  InferenceRunApiResponse,
  TaskSummary,
  ThresholdErrorSummary,
  ThresholdPerClass,
  ThresholdResult,
} from '../../api'
import { PageHeader } from '../../components/platform/PageHeader'
import { platformRepository } from '../../platform/repository'
import type { ModelArtifact } from '../../platform/types'
import { annotationFrameSearch, type WorkflowNavigate } from '../../workflowHandoff'
import { ERROR_FILTER_OPTIONS, errorJumpNote, matchesErrorFilter, type ErrorFilter } from './thresholdErrorPresentation'
import { hardExampleSourceId } from './hardExampleLinks'

const POLL_MS = 2000
const statusColors: Record<string, string> = {
  queued: 'gold', running: 'processing', completed: 'success', failed: 'error', cancelled: 'default', interrupted: 'warning',
}

const formatTime = (value: string) => formatBeijingDateTime(value)
const formatSeconds = (ms: number) => `${(ms / 1000).toFixed(1)} 秒`

/** Polls one active evaluation until it reaches a terminal status. */
function useEvaluationPolling(
  run: EvaluationRunApiResponse | null,
  setRun: (run: EvaluationRunApiResponse) => void,
  onSettled?: (run: EvaluationRunApiResponse) => void,
) {
  const active = run?.status === 'queued' || run?.status === 'running'
  const runId = run?.id
  useEffect(() => {
    if (!active || !runId) return
    let cancelled = false
    let warned = false
    const timer = window.setInterval(() => {
      void api.refreshEvaluation(runId)
        .then((next) => {
          if (cancelled) return
          warned = false
          setRun(next)
          if (next.status !== 'queued' && next.status !== 'running') onSettled?.(next)
        })
        .catch(() => { if (!cancelled && !warned) { warned = true; message.warning('评估状态刷新失败，正在重试') } })
    }, POLL_MS)
    return () => { cancelled = true; window.clearInterval(timer) }
  }, [active, runId, setRun, onSettled])
  return active
}

export default function EvaluationPage({ onNavigate }: { onNavigate?: WorkflowNavigate }) {
  const [initialRun, setInitialRun] = useState<EvaluationRunApiResponse | null>(null)
  const [activeTab, setActiveTab] = useState('threshold')
  const [linkLoading, setLinkLoading] = useState(() => typeof window !== 'undefined' && Boolean(hardExampleSourceId('evaluation', window.location.search)))
  const [linkError, setLinkError] = useState('')
  useEffect(() => {
    const id = hardExampleSourceId('evaluation', window.location.search)
    if (!id) return
    let active = true
    api.getEvaluation(id).then((detail) => {
      if (!active) return
      setInitialRun(detail); setActiveTab(detail.kind)
    }).catch((error) => { if (active) setLinkError(error instanceof Error ? error.message : '评估记录加载失败') })
      .finally(() => { if (active) setLinkLoading(false) })
    return () => { active = false }
  }, [])
  return <div className="platform-stack evaluation-page">
    <PageHeader
      title="模型评估"
      description="用生产 ONNX 推理路径跑出来的两条证据：推荐置信度阈值，以及无目标素材上的误报率。"
    />
    {linkError && <Alert type="error" showIcon message="来源评估记录加载失败" description={linkError} />}
    {linkLoading ? <Spin tip="正在加载来源评估记录"><div style={{ minHeight: 80 }} /></Spin> : <Tabs
      activeKey={activeTab} onChange={setActiveTab}
      items={[
        { key: 'threshold', label: '阈值推荐', children: <ThresholdTab onNavigate={onNavigate} initialRun={initialRun?.kind === 'threshold' ? initialRun : null} /> },
        { key: 'false_alarm', label: '误报测试', children: <FalseAlarmTab initialRun={initialRun?.kind === 'false_alarm' ? initialRun : null} /> },
      ]}
    />}
  </div>
}

function ThresholdTab({ onNavigate, initialRun }: { onNavigate?: WorkflowNavigate; initialRun: EvaluationRunApiResponse | null }) {
  const [form] = Form.useForm()
  const [models, setModels] = useState<ModelArtifact[]>([])
  const [runs, setRuns] = useState<EvaluationRunApiResponse[]>([])
  const [run, setRun] = useState<EvaluationRunApiResponse | null>(initialRun)
  const [loading, setLoading] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const modelId = Form.useWatch('modelId', form) as string | undefined
  // Re-list (without stealing the selection) once a run settles, so the history
  // row stops showing "运行中" and the new run stays the one on screen.
  const refreshHistory = useCallback(() => {
    if (modelId) loadHistory(modelId, false)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [modelId])
  const polling = useEvaluationPolling(run, setRun, refreshHistory)

  useEffect(() => {
    platformRepository.listModels({})
      .then((items) => {
        setModels(items)
        const first = items.find((model) => model.id === initialRun?.model_version_id) ?? items.find((model) => model.status === 'published') ?? items[0]
        if (first) form.setFieldValue('modelId', first.id)
      })
      .catch((error) => message.error(error instanceof Error ? error.message : '模型清单加载失败'))
  }, [form])

  const loadHistory = (id: string, openLatest = true) => {
    setLoading(true)
    api.listEvaluations({ kind: 'threshold', model_version_id: id, include_results: false, limit: 20 })
      .then((items) => {
        setRuns(items)
        if (!openLatest) return
        const latest = items.find((item) => item.status === 'completed') ?? items[0]
        if (latest) void openRun(latest.id)
      })
      .catch((error) => message.error(error instanceof Error ? error.message : '评估历史加载失败'))
      .finally(() => setLoading(false))
  }

  const openRun = async (id: string) => {
    try { setRun(await api.getEvaluation(id)) }
    catch (error) { message.error(error instanceof Error ? error.message : '评估结果加载失败') }
  }

  useEffect(() => {
    if (modelId) loadHistory(modelId, !initialRun || modelId !== initialRun.model_version_id)
    else { setRuns([]); if (!initialRun) setRun(null) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [modelId])

  const submit = async () => {
    try {
      const values = await form.validateFields()
      setSubmitting(true)
      const input: CreateEvaluationRunApiRequest = {
        kind: 'threshold',
        model_version_id: values.modelId,
        split: values.split,
        max_images: values.maxImages ?? undefined,
      }
      const created = await api.createEvaluation(input)
      setRun(created)
      // Only refresh the table; re-opening the newest *completed* run here
      // would replace `created` and the poller would watch the old run.
      if (modelId) loadHistory(modelId, false)
      created.status === 'failed'
        ? message.error(created.message || '阈值评估失败')
        : message.info('阈值评估已提交')
    } catch (error) {
      message.error(error instanceof Error ? error.message : '阈值评估提交失败')
    } finally { setSubmitting(false) }
  }

  const result = run?.result && run.result.kind === 'threshold' ? run.result as ThresholdResult : null
  const columns: ColumnsType<EvaluationRunApiResponse> = [
    { title: '时间', key: 'created', width: 160, render: (_, row) => formatTime(row.created_at) },
    { title: '划分', key: 'split', width: 70, render: (_, row) => String(row.config.split ?? '—') },
    {
      title: '状态', key: 'status', width: 120,
      render: (_, row) => <Tag color={statusColors[row.status] ?? 'default'}>{row.status === 'completed' ? '已完成' : row.status === 'running' ? `运行中 ${Math.round(row.progress)}%` : row.status === 'queued' ? '排队中' : row.status === 'failed' ? '失败' : '已取消'}</Tag>,
    },
    { title: '', key: 'open', width: 70, render: (_, row) => <Button size="small" onClick={() => void openRun(row.id)}>打开</Button> },
  ]

  return <div className="evaluation-grid">
    <section className="platform-panel">
      <div className="platform-panel-heading"><div><h3>运行阈值推荐</h3><p>在同一份带标签的验证/测试集上，用生产 ONNX 路径算出 P/R/F1 曲线</p></div></div>
      <Form form={form} layout="vertical" initialValues={{ split: 'val' }}>
        <Form.Item name="modelId" label="模型版本" rules={[{ required: true, message: '请选择模型' }]}>
          <Select
            placeholder="选择一个模型版本"
            options={models.map((model) => ({ value: model.id, label: `${model.name} v${model.version} · ${model.status}` }))}
          />
        </Form.Item>
        <Form.Item name="split" label="评估划分"><Select options={[{ value: 'val', label: '验证集 val' }, { value: 'test', label: '测试集 test' }]} /></Form.Item>
        <Form.Item name="maxImages" label="最多图片数（可选）" extra="先小后大：先用 200–500 张确认标签与类别映射没问题，再跑全量。">
          <InputNumber min={1} max={5000} placeholder="不填则跑完整划分" style={{ width: '100%' }} />
        </Form.Item>
        <Button block type="primary" icon={<Play size={15} />} loading={submitting || polling} onClick={() => void submit()}>开始评估</Button>
        <Alert
          style={{ marginTop: 12 }}
          type="info"
          showIcon
          message="阈值不是说模型好坏，是挑工作点"
          description="曲线上的每个点对应一个置信度：越低召回越高、误检越多。生产默认 0.25 没有依据，请用这里的推荐值替换。"
        />
      </Form>
      <div className="platform-panel-heading" style={{ marginTop: 16 }}>
        <div><h3>历史</h3><p>同一模型最近 20 次阈值评估</p></div>
        <Button size="small" icon={<RefreshCw size={13} />} onClick={() => modelId && loadHistory(modelId)}>刷新</Button>
      </div>
      <Table rowKey="id" size="small" loading={loading} columns={columns} dataSource={runs} pagination={false} locale={{ emptyText: '还没有阈值评估' }} />
    </section>

    <section className="platform-panel">
      <div className="platform-panel-heading"><div><h3>结果</h3><p>{run ? `${run.id} · ${run.message}` : '选择模型后显示最近一次结果'}</p></div></div>
      {!run
        ? <Empty description="还没有可显示的阈值评估" />
        : !result
          ? <Alert type={run.status === 'failed' ? 'error' : 'info'} showIcon message={run.status === 'failed' ? '评估失败' : '评估进行中'} description={run.message} />
          : <ThresholdResultView result={result} runId={run.id} datasetReleaseId={run.dataset_release_id} onNavigate={onNavigate} />}
    </section>
  </div>
}

function ThresholdResultView({ result, runId, datasetReleaseId, onNavigate }: { result: ThresholdResult; runId: string; datasetReleaseId: string | null; onNavigate?: WorkflowNavigate }) {
  const best = result.best
  const perClassColumns: ColumnsType<ThresholdPerClass> = [
    { title: '类别', dataIndex: 'class_name', key: 'name' },
    { title: '标注框数', dataIndex: 'support', key: 'support', width: 90 },
    { title: '推荐阈值', key: 'threshold', width: 90, render: (_, row) => row.best ? row.best.threshold.toFixed(2) : '—' },
    { title: '精确率', key: 'p', width: 80, render: (_, row) => row.best ? row.best.precision.toFixed(3) : '—' },
    { title: '召回率', key: 'r', width: 80, render: (_, row) => row.best ? row.best.recall.toFixed(3) : '—' },
    { title: 'F1', key: 'f1', width: 80, render: (_, row) => row.best ? row.best.f1.toFixed(3) : '—' },
  ]
  return <div className="evaluation-result-stack">
    <Descriptions size="small" bordered column={2}>
      <Descriptions.Item label="样本数">{result.sample_count}</Descriptions.Item>
      <Descriptions.Item label="标注框">{result.ground_truth_count ?? '—'}</Descriptions.Item>
      <Descriptions.Item label="预测框">{result.prediction_count ?? '—'}</Descriptions.Item>
      <Descriptions.Item label="划分">{result.split ?? '—'}</Descriptions.Item>
    </Descriptions>
    {best
      ? <div className="evaluation-best">
          <Statistic title="推荐置信度" value={best.threshold} precision={2} />
          <Statistic title="精确率" value={best.precision} precision={3} />
          <Statistic title="召回率" value={best.recall} precision={3} />
          <Statistic title="F1" value={best.f1} precision={3} />
        </div>
      : <Alert type="warning" showIcon message="没有可用的推荐阈值" description="这组样本上 F1 全程为 0：预测框和标注框没有在 IoU≥0.5、同类别下匹配上，先检查类别映射和标签格式。" />}
    <div className="training-chart">
      <h3>精确率 / 召回率 / F1 随阈值变化</h3>
      <ResponsiveContainer width="100%" height={280}>
        <LineChart data={result.curve}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e7ecea" />
          <XAxis dataKey="threshold" label={{ value: '置信度阈值', position: 'insideBottomRight', offset: -4 }} />
          <YAxis domain={[0, 1]} />
          <Tooltip />
          <Legend />
          <Line type="monotone" dataKey="precision" name="精确率" stroke="#1677ff" strokeWidth={2} dot={false} />
          <Line type="monotone" dataKey="recall" name="召回率" stroke="#0f8f83" strokeWidth={2} dot={false} />
          <Line type="monotone" dataKey="f1" name="F1" stroke="#d46b08" strokeWidth={2} dot={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
    <Table rowKey="class_id" size="small" columns={perClassColumns} dataSource={result.per_class} pagination={false} locale={{ emptyText: '没有类别数据' }} />
    {result.errors && datasetReleaseId
      ? <ErrorExamples
          runId={runId}
          datasetReleaseId={datasetReleaseId}
          summary={result.errors}
          taskId={result.task_id}
          onNavigate={onNavigate}
        />
      : null}
  </div>
}

const ERROR_CARD_LIMIT = 60

function ErrorExamples({ runId, datasetReleaseId, summary, taskId, onNavigate }: {
  runId: string
  datasetReleaseId: string
  summary: ThresholdErrorSummary
  taskId?: string | null
  onNavigate?: WorkflowNavigate
}) {
  const [report, setReport] = useState<EvaluationErrorReport>()
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [filter, setFilter] = useState<ErrorFilter>('all')
  const [selectedImages, setSelectedImages] = useState<string[]>([])
  const addExamples = async (paths: string[]) => {
    try {
      const result = await api.hardExamplesFromEvaluation(runId, { image_relpaths: paths })
      const added = result.results.filter((item) => item.id && !item.duplicate).length
      const duplicates = result.results.filter((item) => item.duplicate).length
      message.info(`新增 ${added} 条，重复 ${duplicates} 条，失败 ${result.results.length - added - duplicates} 条`)
      setSelectedImages([])
    } catch (error) { message.error(error instanceof Error ? error.message : '加入难例失败') }
  }

  useEffect(() => {
    let active = true
    setLoading(true)
    api.getEvaluationErrors(runId)
      .then((next) => { if (active) { setReport(next); setError('') } })
      .catch((reason) => { if (active) setError(reason instanceof Error ? reason.message : '错例加载失败') })
      .finally(() => { if (active) setLoading(false) })
    return () => { active = false }
  }, [runId])

  const images = (report?.images ?? []).filter((image) => matchesErrorFilter(image, filter))
  const visible = images.slice(0, ERROR_CARD_LIMIT)
  return <div className="evaluation-errors">
    <div className="platform-panel-heading">
      <div>
        <h3>错例（阈值 {summary.threshold.toFixed(2)}）</h3>
        <p>
          共 {summary.image_count} 张有错 · 误检 {summary.false_positive} · 漏检 {summary.false_negative} · 类别错 {summary.wrong_class}
          {summary.truncated ? '（错例明细最多保存 300 张）' : ''}
        </p>
      </div>
      <Segmented
        size="small"
        value={filter}
        onChange={(value) => setFilter(value as ErrorFilter)}
        options={ERROR_FILTER_OPTIONS}
      />
      <Button size="small" disabled={!selectedImages.length} onClick={() => void addExamples(selectedImages)}>所选加入难例（{selectedImages.length}）</Button>
    </div>
    {loading ? <Spin /> : error
      ? <Alert type="warning" showIcon message="错例明细不可用" description={error} />
      : !visible.length
        ? <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="这个筛选下没有错例" />
        : <>
            <div className="evaluation-error-grid">
              {visible.map((image) => <ErrorImageCard
                key={image.image_relpath}
                image={image}
                datasetReleaseId={datasetReleaseId}
                taskId={report?.task_id ?? taskId}
                onNavigate={onNavigate}
                checked={selectedImages.includes(image.image_relpath)}
                onToggle={(checked) => setSelectedImages((current) => checked ? [...current, image.image_relpath] : current.filter((path) => path !== image.image_relpath))}
                onAdd={() => void addExamples([image.image_relpath])}
              />)}
            </div>
            {images.length > visible.length && <p className="evaluation-error-note">还有 {images.length - visible.length} 张未显示，先修前 {ERROR_CARD_LIMIT} 张。</p>}
          </>}
  </div>
}

function ErrorImageCard({ image, datasetReleaseId, taskId, onNavigate, checked, onToggle, onAdd }: {
  image: EvaluationErrorImage
  datasetReleaseId: string
  taskId?: string | null
  onNavigate?: WorkflowNavigate
  checked: boolean
  onToggle: (checked: boolean) => void
  onAdd: () => void
}) {
  const width = image.width || 1000
  const height = image.height || 1000
  return <div className="evaluation-error-card">
    <div className="evaluation-error-image">
      <img src={api.getDatasetReleaseImageUrl(datasetReleaseId, image.image_relpath)} alt={image.image_name} loading="lazy" />
      <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none">
        {image.false_positives.map((box, index) => <rect
          key={`fp-${index}`}
          x={box.box[0]} y={box.box[1]}
          width={Math.max(1, box.box[2] - box.box[0])} height={Math.max(1, box.box[3] - box.box[1])}
          fill="none" stroke={box.wrong_class_of ? '#722ed1' : '#ff4d4f'} strokeWidth={3} vectorEffect="non-scaling-stroke"
        />)}
        {image.false_negatives.map((box, index) => <rect
          key={`fn-${index}`}
          x={box.box[0]} y={box.box[1]}
          width={Math.max(1, box.box[2] - box.box[0])} height={Math.max(1, box.box[3] - box.box[1])}
          fill="none" stroke="#faad14" strokeDasharray="6 4" strokeWidth={3} vectorEffect="non-scaling-stroke"
        />)}
      </svg>
    </div>
    <div className="evaluation-error-meta">
      <Checkbox checked={checked} onChange={(event) => onToggle(event.target.checked)}>选择错例</Checkbox>
      <strong title={image.image_name}>{image.image_name}</strong>
      <span className="evaluation-error-badges">
        {image.false_negative > 0 && <Tag color="gold">漏检 {image.false_negative}</Tag>}
        {image.false_positive > 0 && <Tag color="red">误检 {image.false_positive}</Tag>}
        {image.wrong_class > 0 && <Tag color="purple">类别错 {image.wrong_class}</Tag>}
      </span>
      {onNavigate && taskId && image.frame_id && image.frame_available !== false
        ? <Button size="small" onClick={() => onNavigate('annotation', { search: annotationFrameSearch(taskId, image.frame_id!) })}>去标注</Button>
        : <small className="evaluation-error-note">{errorJumpNote(image, Boolean(taskId))}</small>}
      <Button size="small" onClick={onAdd}>加入难例</Button>
    </div>
    <span className="evaluation-error-legend"><i className="is-false-positive" />误检 <i className="is-false-negative" />漏检 <i className="is-wrong-class" />类别错</span>
  </div>
}

function FalseAlarmTab({ initialRun }: { initialRun: EvaluationRunApiResponse | null }) {
  const [form] = Form.useForm()
  const [videoRuns, setVideoRuns] = useState<InferenceRunApiResponse[]>([])
  const [tasks, setTasks] = useState<TaskSummary[]>([])
  const [run, setRun] = useState<EvaluationRunApiResponse | null>(initialRun)
  const [submitting, setSubmitting] = useState(false)
  const [selectedFrames, setSelectedFrames] = useState<number[]>([])
  const [taskId, setTaskId] = useState<string>()
  const confidence = Form.useWatch('confidence', form) ?? 0.25
  const polling = useEvaluationPolling(run, setRun)

  useEffect(() => {
    api.listInferenceRunsPage({ mode: 'video', status: 'completed', page_size: 100 })
      .then((page) => {
        setVideoRuns(page.items)
        if (page.items[0]) form.setFieldValue('runId', page.items[0].id)
      })
      .catch((error) => message.error(error instanceof Error ? error.message : '视频推理记录加载失败'))
    api.tasks().then(setTasks).catch(() => message.warning('任务列表加载失败，请刷新后重试'))
  }, [form])

  const submit = async () => {
    try {
      const values = await form.validateFields()
      setSubmitting(true)
      setSelectedFrames([])
      const created = await api.createEvaluation({
        kind: 'false_alarm',
        inference_run_id: values.runId,
        confidence: values.confidence,
        consecutive: values.consecutive,
        cooldown_seconds: values.cooldown,
      })
      setRun(created)
      created.status === 'failed'
        ? message.error(created.message || '误报测试失败')
        : message.info('误报测试已提交')
    } catch (error) {
      message.error(error instanceof Error ? error.message : '误报测试提交失败')
    } finally { setSubmitting(false) }
  }

  const addNegatives = async () => {
    if (!run) return
    if (!taskId) return message.warning('请选择要加入的任务')
    if (!selectedFrames.length) return message.warning('请先勾选误报帧')
    try {
      const response = await api.createNegativeSamples(run.id, { task_id: taskId, frame_indices: selectedFrames })
      message.success(`已加入 ${response.imported_count} 帧到标注批次 ${response.batch_id}${response.annotation_synced ? '' : '（标注同步稍后自动进行）'}`)
      if (response.failures?.length) showImageImportFailures(response.failures, response.imported_count)
      setSelectedFrames([])
    } catch (error) {
      const failures = imageImportFailures(error)
      if (failures) showImageImportFailures(failures, 0)
      else message.error(error instanceof Error ? error.message : '加入负样本失败')
    }
  }

  const addAlarmExamples = async (frames = selectedFrames) => {
    if (!run || !frames.length) return
    try {
      const result = await api.hardExamplesFromEvaluation(run.id, { task_id: taskId || undefined, frame_indices: frames })
      const added = result.results.filter((item) => item.id && !item.duplicate).length
      const duplicates = result.results.filter((item) => item.duplicate).length
      message.info(`新增 ${added} 条，重复 ${duplicates} 条，失败 ${result.results.length - added - duplicates} 条`)
    } catch (error) { message.error(error instanceof Error ? error.message : '加入难例失败') }
  }

  const result = run?.result && run.result.kind === 'false_alarm' ? run.result as FalseAlarmResult : null
  const perClassColumns: ColumnsType<FalseAlarmResult['per_class'][number]> = [
    { title: '类别', dataIndex: 'class_name', key: 'name' },
    { title: '误报次数', dataIndex: 'alarms', key: 'alarms', width: 90 },
    { title: '检出帧数', dataIndex: 'frames_detected', key: 'frames', width: 90 },
    { title: '检出框数', dataIndex: 'detections', key: 'detections', width: 90 },
  ]

  return <div className="evaluation-grid">
    <section className="platform-panel">
      <div className="platform-panel-heading"><div><h3>运行误报测试</h3><p>对一条已完成的视频推理结果套用报警规则，统计每小时会误报几次</p></div></div>
      <Form form={form} layout="vertical" initialValues={{ confidence: 0.25, consecutive: 3, cooldown: 30 }}>
        <Form.Item name="runId" label="视频推理记录" rules={[{ required: true, message: '请选择一条视频推理记录' }]}>
          <Select
            placeholder={videoRuns.length ? '选择一条已完成的视频推理' : '还没有已完成的视频推理'}
            options={videoRuns.map((item) => ({ value: item.id, label: `${formatTime(item.created_at)} · ${item.runtime.toUpperCase()} · conf ${item.confidence.toFixed(2)}` }))}
          />
        </Form.Item>
        <div className="inference-confidence-heading"><div><strong>分析阈值</strong><span>只有高于此值的检测才参与报警判定</span></div><output className="inference-confidence-value">{Number(confidence).toFixed(2)}</output></div>
        <Form.Item name="confidence"><Slider min={0.05} max={0.95} step={0.05} /></Form.Item>
        <Form.Item name="consecutive" label="连续帧数" extra="同一类别连续 N 帧检出才触发报警，单帧闪烁不报警。"><InputNumber min={1} max={100} style={{ width: '100%' }} /></Form.Item>
        <Form.Item name="cooldown" label="冷却时间（秒）" extra="报警后目标仍在画面里时的静默时间。"><InputNumber min={0} max={3600} style={{ width: '100%' }} /></Form.Item>
        <Button block type="primary" icon={<Play size={15} />} loading={submitting || polling} onClick={() => void submit()}>开始测试</Button>
      </Form>
      <Alert
        style={{ marginTop: 12 }}
        type="warning"
        showIcon
        icon={<ShieldAlert size={16} />}
        message="用无目标素材才算误报"
        description="选一条本来不该报警的视频（空场地、正常产线）。有目标的素材跑出来的是检出率，不是误报率。"
      />
    </section>

    <section className="platform-panel">
      <div className="platform-panel-heading"><div><h3>结果</h3><p>{run ? `${run.id} · ${run.message}` : '提交后在这里查看报警统计和误报帧'}</p></div></div>
      {!run
        ? <Empty description="还没有误报测试结果" />
        : !result
          ? <Alert type={run.status === 'failed' ? 'error' : 'info'} showIcon message={run.status === 'failed' ? '测试失败' : '测试进行中'} description={run.message} />
          : <>
              <div className="evaluation-best">
                <Statistic title="每小时报警" value={result.totals.alarms_per_hour ?? '—'} precision={1} />
                <Statistic title="每千帧报警" value={result.totals.alarms_per_1000_frames ?? "—"} precision={1} />
                <Statistic title="报警次数" value={result.totals.alarms} />
                <Statistic title="有检出帧数" value={result.totals.frames_with_detections} />
                <Statistic title="视频时长" value={result.video.duration_seconds} precision={1} suffix="秒" />
              </div>
              {result.video.incomplete && <Alert type="warning" showIcon message={`视频未完整处理：实际 ${result.totals.processed_frames ?? '—'} 帧，源文件声明 ${result.video.source_frame_count ?? '—'} 帧；统计基于实际处理帧数。`} />}
              <Table rowKey="class_id" size="small" columns={perClassColumns} dataSource={result.per_class} pagination={false} locale={{ emptyText: '没有任何类别被检出' }} />
              <div className="platform-panel-heading" style={{ marginTop: 16 }}>
                <div><h3>报警帧</h3><p>{result.alarm_frames_truncated ? '报警太多，只列出前若干帧；勾选后加入负样本' : '勾选误报帧，加入新的标注批次作为负样本'}</p></div>
                <div className="inference-history-toolbar">
                  <Select
                    style={{ width: 150 }}
                    placeholder="选择任务"
                    value={taskId}
                    onChange={setTaskId}
                    options={tasks.map((task) => ({ value: task.id, label: task.display_name || task.id }))}
                  />
                  <Button icon={<ClipboardCheck size={15} />} disabled={!selectedFrames.length} onClick={() => void addNegatives()}>加入负样本（{selectedFrames.length}）</Button>
                  <Button disabled={!selectedFrames.length} onClick={() => void addAlarmExamples()}>加入难例（{selectedFrames.length}）</Button>
                </div>
              </div>
              {result.alarm_frames.length
                ? <div className="evaluation-frame-grid">
                    {result.alarm_frames.map((frame) => <AlarmFrameCard
                      key={`${frame.frame_index}-${frame.class_id}`}
                      frame={frame}
                      checked={selectedFrames.includes(frame.frame_index)}
                      onToggle={(checked) => setSelectedFrames((current) => checked ? [...current, frame.frame_index] : current.filter((index) => index !== frame.frame_index))}
                      onAdd={() => void addAlarmExamples([frame.frame_index])}
                    />)}
                  </div>
                : <Empty description="这次没有报警" />}
            </>
      }
    </section>
  </div>
}

function AlarmFrameCard({ frame, checked, onToggle, onAdd }: { frame: FalseAlarmFrame; checked: boolean; onToggle: (checked: boolean) => void; onAdd: () => void }) {
  return <div className={`evaluation-frame${checked ? ' is-selected' : ''}`}>
    <Checkbox checked={checked} onChange={(event) => onToggle(event.target.checked)} />
    {frame.image_path
      ? <img src={api.getArtifactUrl(frame.image_path)} alt={`第 ${frame.frame_index} 帧`} loading="lazy" />
      : <div className="evaluation-frame-placeholder">未保存图片</div>}
    <span className="evaluation-frame-meta">
      <strong>{frame.class_name} · {frame.confidence.toFixed(2)}</strong>
      <small>帧 {frame.frame_index} · {formatSeconds(frame.timestamp_ms)}</small>
    </span>
    <Button size="small" onClick={onAdd}>加入难例</Button>
  </div>
}
