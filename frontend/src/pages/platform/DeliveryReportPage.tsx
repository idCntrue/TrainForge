import { formatBeijingDateTime } from '../../time'
import { useEffect, useMemo, useState } from 'react'
import { Alert, Button, Empty, Select, Skeleton, Tag, Tooltip, message } from 'antd'
import { Download, ExternalLink, FileText, Printer, RefreshCw, ShieldAlert, ShieldCheck } from 'lucide-react'

import { api } from '../../api'
import type {
  DatasetReleaseSummary,
  DeliveryReportQuery,
  DeliveryReportSummary,
  EvaluationRunApiResponse,
  ModelVersionApiResponse,
  TrainingRunApiResponse,
} from '../../api'
import { PageHeader } from '../../components/platform/PageHeader'

const statusPresentation: Record<DeliveryReportSummary['verdict']['status'], { label: string; color: string }> = {
  ready: { label: '通过验收', color: 'success' },
  trial: { label: '可试用', color: 'warning' },
  insufficient: { label: '证据不足', color: 'error' },
}

const modelStatusLabel: Record<string, string> = {
  published: '已发布',
  candidate: '候选',
  blocked: '已阻断',
  archived: '已归档',
}

const formatTime = (value?: string | null) =>
  formatBeijingDateTime(value)

const evaluationLabel = (evaluation: EvaluationRunApiResponse) => {
  const split = typeof evaluation.config.split === 'string' ? evaluation.config.split : '—'
  const result = evaluation.result && 'best' in evaluation.result ? evaluation.result : null
  const threshold = result?.best && typeof result.best.threshold === 'number' ? result.best.threshold.toFixed(2) : null
  const when = formatTime(evaluation.finished_at)
  return threshold ? `${split} 集 · 阈值 ${threshold} · ${when}` : `${split} 集 · ${when}`
}

export default function DeliveryReportPage() {
  const [releases, setReleases] = useState<DatasetReleaseSummary[]>([])
  const [runs, setRuns] = useState<TrainingRunApiResponse[]>([])
  const [models, setModels] = useState<ModelVersionApiResponse[]>([])
  const [evaluations, setEvaluations] = useState<EvaluationRunApiResponse[]>([])
  const [listsLoading, setListsLoading] = useState(true)
  const [listsError, setListsError] = useState<string | null>(null)

  const [releaseId, setReleaseId] = useState<string | undefined>()
  const [runId, setRunId] = useState<string | undefined>()
  const [modelId, setModelId] = useState<string | undefined>()
  const [evaluationId, setEvaluationId] = useState<string | undefined>()

  const [summary, setSummary] = useState<DeliveryReportSummary | null>(null)
  const [summaryLoading, setSummaryLoading] = useState(false)
  const [summaryError, setSummaryError] = useState<string | null>(null)
  const [downloading, setDownloading] = useState(false)

  const loadLists = async () => {
    setListsLoading(true)
    try {
      const [releaseItems, runItems, modelItems, evaluationItems] = await Promise.all([
        api.releases(),
        api.listTrainingRuns(),
        api.listModelVersions(),
        api.listEvaluations({ kind: 'threshold', status: 'completed', include_results: false, limit: 500 }),
      ])
      setReleases(releaseItems.filter((release) => release.status === 'published'))
      setRuns(runItems.filter((run) => run.status === 'completed'))
      setModels(modelItems)
      setEvaluations(evaluationItems)
      setListsError(null)
    } catch (error) {
      setListsError(error instanceof Error ? error.message : '加载数据集与模型列表失败')
    } finally {
      setListsLoading(false)
    }
  }

  useEffect(() => {
    void loadLists()
  }, [])

  const runsForRelease = useMemo(
    () => runs.filter((run) => run.dataset_release_id === releaseId),
    [runs, releaseId],
  )
  const modelsForRelease = useMemo(
    () => models.filter((model) => model.dataset_release_id === releaseId && model.status !== 'archived'),
    [models, releaseId],
  )
  const evaluationsForModel = useMemo(
    () => evaluations.filter((evaluation) => evaluation.model_version_id === modelId),
    [evaluations, modelId],
  )
  const selectedRelease = releases.find((release) => release.id === releaseId)

  // Default the chain to the strongest evidence: a published model, then its
  // training run, then its latest completed threshold evaluation.
  useEffect(() => {
    if (!releaseId || runId || modelId) return
    const preferred = modelsForRelease.find((model) => model.status === 'published') ?? modelsForRelease[0]
    if (preferred) {
      setModelId(preferred.id)
      setRunId(preferred.training_run_id)
      return
    }
    if (runsForRelease[0]) setRunId(runsForRelease[0].id)
  }, [releaseId, runId, modelId, modelsForRelease, runsForRelease])

  useEffect(() => {
    if (!modelId || evaluationId) return
    // A threshold curve on the held-out test split is the evidence the report
    // can accept; fall back to the latest completed evaluation otherwise.
    const preferred =
      evaluationsForModel.find((evaluation) => evaluation.config.split === 'test') ?? evaluationsForModel[0]
    if (preferred) setEvaluationId(preferred.id)
  }, [modelId, evaluationId, evaluationsForModel])

  const query = useMemo<DeliveryReportQuery | null>(
    () => (releaseId ? {
      release_id: releaseId,
      training_run_id: runId ?? null,
      model_id: modelId ?? null,
      evaluation_id: evaluationId ?? null,
    } : null),
    [releaseId, runId, modelId, evaluationId],
  )

  useEffect(() => {
    if (!query) {
      setSummary(null)
      setSummaryError(null)
      return
    }
    const controller = new AbortController()
    setSummaryLoading(true)
    const timer = window.setTimeout(() => {
      api.deliveryReportSummary(query, controller.signal)
        .then((next) => {
          if (controller.signal.aborted) return
          setSummary(next)
          setSummaryError(null)
        })
        .catch((error: unknown) => {
          if (controller.signal.aborted) return
          setSummary(null)
          setSummaryError(error instanceof Error ? error.message : '生成报告摘要失败')
        })
        .finally(() => {
          if (!controller.signal.aborted) setSummaryLoading(false)
        })
    }, 250)
    return () => {
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [query])

  const documentUrl = useMemo(() => (query && summary ? api.deliveryReportDocumentUrl(query) : null), [query, summary])

  const changeRelease = (value: string) => {
    setReleaseId(value)
    setRunId(undefined)
    setModelId(undefined)
    setEvaluationId(undefined)
  }

  const changeRun = (value?: string) => {
    setRunId(value)
    if (modelId) {
      const model = models.find((item) => item.id === modelId)
      if (model && value && model.training_run_id !== value) setModelId(undefined)
    }
  }

  const changeModel = (value?: string) => {
    setModelId(value)
    setEvaluationId(undefined)
    const model = models.find((item) => item.id === value)
    if (model) setRunId(model.training_run_id)
  }

  const download = async () => {
    if (!query) return
    setDownloading(true)
    try {
      const result = await api.downloadDeliveryReport(query)
      const url = URL.createObjectURL(result.blob)
      const anchor = document.createElement('a')
      anchor.href = url
      anchor.download = result.filename ?? summary?.filename ?? 'delivery-report.zip'
      anchor.click()
      URL.revokeObjectURL(url)
      message.success('交付包已开始下载，内含报告、指标 CSV 与证据文件')
    } catch (error) {
      message.error(error instanceof Error ? error.message : '交付包下载失败')
    } finally {
      setDownloading(false)
    }
  }

  const openDocument = (print: boolean) => {
    if (!documentUrl) return
    window.open(print ? `${documentUrl}&print=1` : documentUrl, '_blank', 'noopener')
  }

  const passed = summary ? summary.verdict.checks.filter((check) => check.passed).length : 0
  const total = summary?.verdict.checks.length ?? 0

  return (
    <div className="delivery-report-page">
      <PageHeader
        title="交付报告"
        description="把数据集、训练、模型门禁与评估证据，整理成客户可验收的报告与文件包。"
        actions={
          <>
            <Button icon={<RefreshCw size={14} />} loading={listsLoading} onClick={() => void loadLists()}>刷新数据</Button>
            <Tooltip title="在新窗口查看并打印">
              <Button icon={<Printer size={14} />} disabled={!documentUrl} onClick={() => openDocument(true)}>导出 PDF</Button>
            </Tooltip>
            <Tooltip title="在新窗口打开完整报告">
              <Button icon={<ExternalLink size={14} />} disabled={!documentUrl} onClick={() => openDocument(false)}>打开报告</Button>
            </Tooltip>
            <Button type="primary" icon={<Download size={14} />} loading={downloading} disabled={!query} onClick={() => void download()}>
              下载交付包
            </Button>
          </>
        }
      />

      <section className="delivery-builder" aria-label="报告范围">
        <div className="delivery-field">
          <label htmlFor="delivery-release">数据集版本</label>
          <Select
            id="delivery-release"
            placeholder={listsLoading ? '加载中…' : '选择已发布的数据集版本'}
            value={releaseId}
            loading={listsLoading}
            showSearch
            optionFilterProp="label"
            onChange={changeRelease}
            options={releases.map((release) => ({
              value: release.id,
              label: `v${release.version} · ${release.display_name || release.task_id}`,
            }))}
          />
        </div>
        <div className="delivery-field">
          <label htmlFor="delivery-run">训练运行</label>
          <Select
            id="delivery-run"
            placeholder={releaseId ? '选择训练记录' : '先选数据集版本'}
            value={runId}
            disabled={!releaseId}
            allowClear
            showSearch
            optionFilterProp="label"
            onChange={changeRun}
            options={runsForRelease.map((run) => ({
              value: run.id,
              label: `${run.name} · ${formatTime(run.finished_at)}`,
            }))}
          />
        </div>
        <div className="delivery-field">
          <label htmlFor="delivery-model">模型版本</label>
          <Select
            id="delivery-model"
            placeholder={releaseId ? '选择模型版本' : '先选数据集版本'}
            value={modelId}
            disabled={!releaseId}
            allowClear
            showSearch
            optionFilterProp="label"
            onChange={changeModel}
            options={modelsForRelease.map((model) => ({
              value: model.id,
              label: `${model.name} v${model.version} · ${modelStatusLabel[model.status] ?? model.status}`,
            }))}
          />
        </div>
        <div className="delivery-field">
          <label htmlFor="delivery-evaluation">评估记录</label>
          <Select
            id="delivery-evaluation"
            placeholder={modelId ? '自动使用 test 集的阈值评估' : '先选模型版本'}
            value={evaluationId}
            disabled={!modelId}
            allowClear
            onChange={(value) => setEvaluationId(value)}
            options={evaluationsForModel.map((evaluation) => ({
              value: evaluation.id,
              label: evaluationLabel(evaluation),
            }))}
          />
        </div>
        <p className="delivery-builder-note">
          {selectedRelease
            ? `将使用 v${selectedRelease.version} 的数据集统计与所选训练/模型/评估记录生成报告；未选评估时优先使用该模型在 test 集上的一次阈值评估。`
            : '选择数据集版本后，报告范围会自动补全为「已发布模型 → 训练记录 → 最新评估」。'}
        </p>
      </section>

      {listsError && <Alert type="error" showIcon message="列表加载失败" description={listsError} />}

      {summary && (
        <section className="delivery-verdict-strip" aria-label="报告摘要">
          <Tag color={statusPresentation[summary.verdict.status].color} className="delivery-verdict-tag">
            {statusPresentation[summary.verdict.status].label}
          </Tag>
          <div className="delivery-strip-item">
            <span>验收条件</span>
            <strong>{passed} / {total} 通过</strong>
          </div>
          <div className="delivery-strip-item">
            <span>证据文件</span>
            <strong>{summary.evidence_count} 项</strong>
          </div>
          <div className={`delivery-strip-item ${summary.warnings.length ? 'has-warning' : ''}`}>
            <span>风险提示</span>
            <strong>
              {summary.warnings.length
                ? <><ShieldAlert size={13} /> {summary.warnings.length} 条</>
                : <><ShieldCheck size={13} /> 无</>}
            </strong>
          </div>
          <div className="delivery-strip-item">
            <span>报告编号</span>
            <strong className="delivery-mono">{summary.report_id}</strong>
          </div>
          <div className="delivery-strip-item">
            <span>生成时间</span>
            <strong>{formatTime(summary.generated_at)}</strong>
          </div>
        </section>
      )}

      {summaryError && (
        <Alert type="warning" showIcon message="这份组合还不能生成报告" description={summaryError} />
      )}

      <section className="delivery-preview" aria-label="报告预览">
        {summaryLoading && !summary ? (
          <div className="delivery-preview-state"><Skeleton active paragraph={{ rows: 10 }} /></div>
        ) : documentUrl ? (
          <iframe key={summary?.report_id} className="delivery-preview-frame" title="交付报告预览" src={documentUrl} />
        ) : (
          <div className="delivery-preview-state">
            <Empty
              image={<FileText size={46} strokeWidth={1.2} color="#8a948f" />}
              description={releaseId ? '正在准备报告预览…' : '选择一个数据集版本开始生成交付报告'}
            />
          </div>
        )}
      </section>
    </div>
  )
}
