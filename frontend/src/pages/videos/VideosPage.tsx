import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Alert,
  Button,
  Checkbox,
  Col,
  Drawer,
  Dropdown,
  Empty,
  Form,
  Input,
  InputNumber,
  Modal,
  Progress,
  Radio,
  Row,
  Select,
  Skeleton,
  Space,
  Tag,
  Tooltip,
  Upload as AntUpload,
  message,
} from 'antd'
import {
  CheckCircle2,
  CircleHelp,
  FileImage,
  FileVideo,
  MoreHorizontal,
  Plus,
  RefreshCw,
  Search,
  Trash2,
} from 'lucide-react'
import dayjs from 'dayjs'

import { api, imageImportFailures } from '../../api'
import { showImageImportFailures, showImageSelectionFailures } from '../../components/ImageImportFailures'
import type { TaskSummary, UploadPhase, VideoCollectionContents, VideoCollectionOverview, VideoCollectionSort, VideoCollectionStage } from '../../api'
import { ImageUploadStatus } from '../../components/ImageUploadStatus'
import { PageHeader } from '../../components/platform/PageHeader'
import { useMobileViewport } from '../../responsive/useMobileViewport'
import { taskDisplayName, taskQualifiedName } from '../../taskPresentation'
import { uploadLimitError, partitionImageUploads, IMAGE_UPLOAD_GUIDANCE } from '../../uploadPolicy'
import { annotationHandoffSearch, reviewHandoffSearch } from '../../workflowHandoff'
import type { WorkflowNavigate } from '../../workflowHandoff'
import {
  collectionKind,
  collectionKindLabel,
  collectionNextStep,
  collectionStage,
  collectionStageColor,
  collectionStageFilterLabel,
  collectionStageLabel,
  collectionStepRail,
  deleteCollectionWarning,
  batchExtractSummary,
  frameExtractDefaults,
  frameExtractParams,
  frameExtractValidationError,
  intervalFrameHint,
  suggestBatchId,
  suggestCollectionId,
  suggestImageBatchId,
} from './videosPresentation'
import type { CollectionStage, FrameExtractFormValues, StageFilter } from './videosPresentation'
import { createRequestGate, resetPageForFilter, scheduleSearch } from './videoPagination'

const tabOrder: StageFilter[] = ['all', 'need-extract', 'need-screen', 'ready', 'annotating', 'done', 'empty', 'all-rejected']
const tabLabel: Record<StageFilter, string> = {
  all: '全部',
  ...collectionStageFilterLabel,
}

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  let value = bytes
  let unit = 0
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024
    unit += 1
  }
  return `${value >= 100 || unit === 0 ? Math.round(value) : value.toFixed(1)} ${units[unit]}`
}

function assetSummary(row: VideoCollectionOverview): string {
  const parts: string[] = []
  if (row.video_count) parts.push(`${row.video_count} 个视频`)
  if (row.image_count) parts.push(`${row.image_count} 张图片`)
  return parts.join(' · ') || '还没有文件'
}

/** 用抽出来的第一张图片当封面；还没抽帧时按素材类型显示图标。 */
function AssetThumb({ frameId, className, kind = 'image' }: {
  frameId: string | null | undefined
  className?: string
  kind?: 'video' | 'image'
}) {
  const [failed, setFailed] = useState(false)
  useEffect(() => { setFailed(false) }, [frameId])
  if (!frameId || failed) {
    return <span className={`video-thumb video-thumb-fallback ${className ?? ''}`} aria-hidden="true">
      {kind === 'video' ? <FileVideo size={20} /> : <FileImage size={20} />}
    </span>
  }
  return (
    <span className={`video-thumb ${className ?? ''}`}>
      <img src={api.getFrameThumbnailUrl(frameId)} alt="" loading="lazy" onError={() => setFailed(true)} />
    </span>
  )
}

function StepRail({ row }: { row: VideoCollectionOverview }) {
  return (
    <ol className="video-rail">
      {collectionStepRail(row).map((cell) => (
        <li key={cell.key} className={`video-rail-step ${cell.state}`}>
          <i aria-hidden="true" />
          <span>{cell.label}</span>
          <small>{cell.value}</small>
        </li>
      ))}
    </ol>
  )
}

type UploadMode = 'video' | 'image'

export default function VideosPage({ tasks, onNavigate, onJobStarted, refreshDashboard }: {
  tasks: TaskSummary[]
  onNavigate: WorkflowNavigate
  onJobStarted: (jobId: string) => void
  refreshDashboard: () => void
}) {
  const isMobile = useMobileViewport()
  const [rows, setRows] = useState<VideoCollectionOverview[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [query, setQuery] = useState('')
  const [debouncedQuery, setDebouncedQuery] = useState('')
  const [page, setPage] = useState(1)
  const [total, setTotal] = useState(0)
  const [counts, setCounts] = useState<Partial<Record<VideoCollectionStage, number>>>({})
  const [sort, setSort] = useState<VideoCollectionSort>('recent_activity')
  const requestGate = useRef(createRequestGate())
  useEffect(() => {
    return scheduleSearch(query, (value) => { if (value !== debouncedQuery) { requestGate.current.invalidate(); resetPageForFilter(setPage, () => setDebouncedQuery(value)) } })
  }, [query])
  const [taskFilter, setTaskFilter] = useState('all')
  const [stageFilter, setStageFilter] = useState<StageFilter>('all')

  const [detailId, setDetailId] = useState<string | null>(null)
  const [detail, setDetail] = useState<VideoCollectionContents | null>(null)
  const [detailLoading, setDetailLoading] = useState(false)
  const [detailError, setDetailError] = useState('')
  const [detailLoadingMore, setDetailLoadingMore] = useState(false)

  const [uploadOpen, setUploadOpen] = useState(false)
  const [uploadMode, setUploadMode] = useState<UploadMode>('video')
  const [uploadFiles, setUploadFiles] = useState<File[]>([])
  const [uploadProgress, setUploadProgress] = useState(0)
  const [uploadPhase, setUploadPhase] = useState<UploadPhase>('uploading')
  const [uploadError, setUploadError] = useState('')
  const [uploading, setUploading] = useState(false)
  const [uploadForm] = Form.useForm<{
    task_id?: string
    collection_id?: string
    autoExtract?: boolean
  } & FrameExtractFormValues>()
  const uploadTaskId = Form.useWatch('task_id', uploadForm) as string | undefined
  const uploadAutoExtract = Form.useWatch('autoExtract', uploadForm) as boolean | undefined
  const uploadInterval = Form.useWatch('interval', uploadForm) as number | undefined

  const [deleteTarget, setDeleteTarget] = useState<VideoCollectionOverview | null>(null)
  const [deleting, setDeleting] = useState(false)

  const [extractTarget, setExtractTarget] = useState<VideoCollectionOverview | null>(null)
  const [extracting, setExtracting] = useState(false)
  const [extractForm] = Form.useForm<FrameExtractFormValues>()
  const extractInterval = Form.useWatch('interval', extractForm) as number | undefined

  const load = useCallback(async () => {
    const id = requestGate.current.start()
    setLoading(true)
    setError('')
    try {
      const result = await api.collectionOverviewsPage({
        page, page_size: 12, q: debouncedQuery.trim() || undefined,
        task_id: taskFilter === 'all' ? undefined : taskFilter,
        stage: stageFilter === 'all' ? undefined : stageFilter, sort,
      })
      if (!requestGate.current.isCurrent(id)) return
      setRows(result.items)
      setTotal(result.total)
      setCounts(result.stage_counts)
      const lastPage = Math.max(1, Math.ceil(result.total / 12))
      if (page > lastPage) setPage(lastPage)
    } catch (e) {
      if (requestGate.current.isCurrent(id)) setError(e instanceof Error ? e.message : '读取素材组失败')
    } finally {
      if (requestGate.current.isCurrent(id)) setLoading(false)
    }
  }, [page, debouncedQuery, taskFilter, stageFilter, sort])

  useEffect(() => {
    void load()
    return () => { requestGate.current.invalidate() }
  }, [load])

  const reloadAll = useCallback(async () => {
    await load()
    refreshDashboard()
  }, [load, refreshDashboard])

  const [generatingJobs, setGeneratingJobs] = useState<Record<string, string>>({})
  const jobTimers = useRef(new Map<string, number>())
  const mounted = useRef(true)
  const reloadAllRef = useRef(reloadAll)
  reloadAllRef.current = reloadAll
  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
      jobTimers.current.forEach((timer) => window.clearTimeout(timer))
      jobTimers.current.clear()
    }
  }, [])

  const watchJob = (jobId: string, collectionId?: string) => {
    if (!mounted.current || jobTimers.current.has(jobId)) return
    if (collectionId) setGeneratingJobs((jobs) => ({ ...jobs, [jobId]: collectionId }))
    const poll = async () => {
      try {
        const job = await api.getJobStatus(jobId)
        if (!mounted.current || !jobTimers.current.has(jobId)) return
        if (['completed', 'failed', 'cancelled'].includes(job.status)) {
          jobTimers.current.delete(jobId)
          setGeneratingJobs((jobs) => { const next = { ...jobs }; delete next[jobId]; return next })
          void reloadAllRef.current()
          return
        }
      } catch {
        if (!mounted.current || !jobTimers.current.has(jobId)) return
      }
      jobTimers.current.set(jobId, window.setTimeout(() => void poll(), 1500))
    }
    jobTimers.current.set(jobId, window.setTimeout(() => void poll(), 1500))
  }

  const taskName = useCallback(
    (taskId: string) => tasks.find((task) => task.id === taskId)?.display_name?.trim() || taskId,
    [tasks],
  )
  const stageCounts = useMemo(() => ({
    ...Object.fromEntries(tabOrder.map((key) => [key, key === 'all' ? 0 : counts[key] ?? 0])),
    all: Object.values(counts).reduce((sum, value) => sum + (value ?? 0), 0),
  }) as Record<StageFilter, number>, [counts])
  const visible = rows

  const openUpload = (taskId?: string) => {
    uploadForm.resetFields()
    uploadForm.setFieldsValue({
      autoExtract: true,
      interval: frameExtractDefaults.interval,
      quality: frameExtractDefaults.quality,
      startSeconds: null,
      endSeconds: null,
      maxFrames: null,
    })
    setUploadMode('video')
    if (taskId) uploadForm.setFieldsValue({ task_id: taskId })
    else if (tasks.length === 1) uploadForm.setFieldsValue({ task_id: tasks[0].id })
    setUploadFiles([])
    setUploadProgress(0)
    setUploadPhase('uploading')
    setUploadError('')
    setUploadOpen(true)
  }

  const submitUpload = async () => {
    const values = await uploadForm.validateFields()
    if (!uploadFiles.length) {
      message.warning(uploadMode === 'image' ? '先选择至少一张图片' : '先选择至少一个视频文件')
      return
    }
    const taskId = values.task_id as string
    try {
      setUploading(true)
      setUploadProgress(0)
      setUploadPhase('uploading')
      setUploadError('')
      if (uploadMode === 'image') {
        const batchId = suggestImageBatchId()
        const result = await api.uploadImages(taskId, batchId, uploadFiles, setUploadProgress, setUploadPhase)
        setUploadOpen(false)
        setUploadFiles([])
        message.success(`已导入 ${result.imported_count} 张图片，可以直接去标注`)
        if (result.failures?.length) showImageImportFailures(result.failures, result.imported_count)
      } else {
        const willExtract = values.autoExtract !== false
        if (willExtract) {
          const invalid = frameExtractValidationError(values)
          if (invalid) {
            message.error(invalid)
            setUploading(false)
            return
          }
        }
        const params = frameExtractParams(values)
        const collectionId = values.collection_id?.trim() || suggestCollectionId(taskId)
        const result = await api.uploadVideos(
          taskId,
          collectionId,
          uploadFiles,
          willExtract ? { batchId: suggestBatchId(), extract: true, params } : undefined,
          setUploadProgress,
          setUploadPhase,
        )
        onJobStarted(result.job_id)
        watchJob(result.job_id, willExtract ? collectionId : undefined)
        setUploadOpen(false)
        setUploadFiles([])
        message.success(willExtract
          ? `已上传 ${result.uploaded_count} 个视频，正在后台生成图片`
          : `已上传 ${result.uploaded_count} 个视频，归档完成后可以生成图片`)
      }
      await reloadAll()
    } catch (e) {
      const failures = imageImportFailures(e)
      setUploadError(e instanceof Error ? e.message : '上传失败，请重试')
      if (failures) showImageImportFailures(failures, 0)
      else message.error(e instanceof Error ? e.message : '上传失败')
    } finally {
      setUploading(false)
      setUploadProgress(0)
    }
  }

  const openExtract = (row: VideoCollectionOverview) => {
    extractForm.resetFields()
    extractForm.setFieldsValue({
      interval: frameExtractDefaults.interval,
      quality: frameExtractDefaults.quality,
      startSeconds: null,
      endSeconds: null,
      maxFrames: null,
    })
    setExtractTarget(row)
  }

  const submitExtract = async () => {
    if (!extractTarget) return
    const values = await extractForm.validateFields()
    const invalid = frameExtractValidationError(values)
    if (invalid) {
      message.error(invalid)
      return
    }
    try {
      setExtracting(true)
      const result = await api.extractFrames(
        extractTarget.id,
        suggestBatchId(),
        frameExtractParams(values),
      )
      onJobStarted(result.job_id)
      watchJob(result.job_id, extractTarget.id)
      setExtractTarget(null)
      message.success('已开始把视频截成图片，完成后这里会显示图片数量')
      await reloadAll()
      refreshDetail()
    } catch (e) {
      message.error(e instanceof Error ? e.message : '生成图片失败')
    } finally {
      setExtracting(false)
    }
  }

  const submitDelete = async (mode: 'record' | 'artifacts' | 'cascade') => {
    if (!deleteTarget) return
    try {
      setDeleting(true)
      await api.deleteVideoCollection(deleteTarget.id, mode !== 'record', mode === 'cascade')
      if (detailId === deleteTarget.id) setDetailId(null)
      setDeleteTarget(null)
      await reloadAll()
      message.success('素材组已删除')
    } catch (e) {
      message.error(e instanceof Error ? e.message : '删除失败')
    } finally {
      setDeleting(false)
    }
  }

  const runNextStep = (row: VideoCollectionOverview) => {
    const step = collectionNextStep(row)
    if (step.action === 'extract') {
      openExtract(row)
      return
    }
    if (step.action === 'upload') {
      openUpload(row.task_id)
      return
    }
    if (step.action === 'review') {
      onNavigate('review', step.search ? { search: step.search } : undefined)
      return
    }
    onNavigate('annotation', { search: annotationHandoffSearch(row.task_id) })
  }

  const loadDetail = useCallback(async (id: string, page: number) => {
    const result = await api.collectionContents(id, page)
    setDetail((current) => (
      page === 1 || !current || current.collection.id !== id
        ? result
        : { ...result, assets: [...current.assets, ...result.assets], asset_page: page }
    ))
  }, [])

  const refreshDetail = useCallback(async () => {
    if (!detailId) return
    try {
      await loadDetail(detailId, 1)
    } catch {
      /* 列表刷新已经给出错误，详情保持上一次内容 */
    }
  }, [detailId, loadDetail])

  useEffect(() => {
    if (!detailId) {
      setDetail(null)
      setDetailError('')
      return
    }
    let cancelled = false
    setDetailLoading(true)
    setDetailError('')
    api.collectionContents(detailId, 1)
      .then((result) => { if (!cancelled) setDetail(result) })
      .catch((e) => { if (!cancelled) setDetailError(e instanceof Error ? e.message : '读取素材组失败') })
      .finally(() => { if (!cancelled) setDetailLoading(false) })
    return () => { cancelled = true }
  }, [detailId])

  const loadMoreAssets = async () => {
    if (!detail) return
    try {
      setDetailLoadingMore(true)
      await loadDetail(detail.collection.id, detail.asset_page + 1)
    } catch (e) {
      message.error(e instanceof Error ? e.message : '加载更多文件失败')
    } finally {
      setDetailLoadingMore(false)
    }
  }

  const detailRow = detail?.collection ?? rows.find((row) => row.id === detailId) ?? null
  const detailStage = detailRow ? collectionStage(detailRow) : null
  const detailStep = detailRow ? collectionNextStep(detailRow) : null

  return (
    <div className="stack video-console">
      <PageHeader
        title="数据导入"
        description="上传视频或图片，整理成可以标注的图片。视频会按固定间隔截成图片，原文件不会被修改。"
        actions={<Space>
          <Button icon={<RefreshCw size={15} />} loading={loading} onClick={() => void load()}>刷新</Button>
          <Button type="primary" icon={<Plus size={16} />} onClick={() => openUpload()}>上传素材</Button>
        </Space>}
      />

      {error ? <Alert type="error" showIcon message="读取素材组失败" description={error} action={<Button size="small" onClick={() => void load()}>重试</Button>} /> : null}

      <section className="platform-panel video-list-panel">
        <div className="platform-panel-heading video-list-heading">
          <div>
            <h3>素材组</h3>
            <p>每组素材走同一条路：上传 → 生成图片 → 筛选 → 标注。点任意一组查看文件清单和图片预览。</p>
          </div>
          <div className="platform-filterbar">
            <Input
              allowClear
              prefix={<Search size={15} />}
              placeholder="搜索任务名、素材组或文件名"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              style={{ width: 232 }}
            />
            <Select
              value={taskFilter}
              onChange={(value) => { requestGate.current.invalidate(); resetPageForFilter(setPage, () => setTaskFilter(value)) }}
              options={[{ value: 'all', label: '全部任务' }, ...tasks.map((task) => ({ value: task.id, label: taskQualifiedName(task) }))]}
            />
            <Select aria-label="排序方式" value={sort} onChange={(value) => { requestGate.current.invalidate(); resetPageForFilter(setPage, () => setSort(value)) }} options={[
              { value: 'recent_activity', label: '按最近活动' },
              { value: 'recent_created', label: '按创建时间' },
            ]} />
          </div>
        </div>

        <div className="video-stage-tabs" role="tablist" aria-label="按进度筛选">
          {tabOrder.map((key) => {
            const count = stageCounts[key]
            const optional = key === 'empty' || key === 'all-rejected'
            if (optional && count === 0) return null
            return (
              <button
                key={key}
                type="button"
                role="tab"
                aria-selected={stageFilter === key}
                className={`video-stage-tab ${stageFilter === key ? 'active' : ''}`}
                onClick={() => { if (stageFilter !== key) { requestGate.current.invalidate(); resetPageForFilter(setPage, () => setStageFilter(key)) } }}
              >
                {tabLabel[key]}
                <em>{count}</em>
              </button>
            )
          })}
        </div>

        {loading && !rows.length ? <Skeleton active paragraph={{ rows: 5 }} /> : null}

        {!loading && !rows.length && stageCounts.all === 0 ? (
          <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="还没有素材">
            <p className="video-empty-hint">
              上传视频会先归档再截成图片；直接上传图片则跳过生成图片这一步，导入后就能筛选和标注。
            </p>
            <Button type="primary" icon={<Plus size={16} />} onClick={() => openUpload()}>上传第一批素材</Button>
          </Empty>
        ) : null}

        {!loading && !rows.length && stageCounts.all > 0 ? <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="没有匹配的素材组" /> : null}

        {rows.length > 0 ? <div className="video-card-list" aria-busy={loading}>
          {visible.map((row) => {
            const stage = collectionStage(row)
            const step = collectionNextStep(row)
            return <article key={row.id} className="video-card" onClick={() => setDetailId(row.id)}>
              <AssetThumb frameId={row.preview_frame_id} kind={row.video_count > 0 ? 'video' : 'image'} className="video-card-thumb" />
              <div className="video-card-main">
                <div className="video-card-head">
                  <strong title={taskQualifiedName(tasks.find((task) => task.id === row.task_id) ?? { id: row.task_id, display_name: null })}>{taskName(row.task_id)}</strong>
                  <Tag color={collectionStageColor[stage]}>{collectionStageLabel[stage]}</Tag>
                  {Object.values(generatingJobs).includes(row.id) ? <Tag color="processing">生成中</Tag> : null}
                  <code>{row.id}</code>
                </div>
                <div className="video-card-meta">
                  <span>{assetSummary(row)}</span>
                  <span>{formatBytes(row.total_size_bytes)}</span>
                  <span>{dayjs(row.created_at).format('YYYY-MM-DD HH:mm')}</span>
                </div>
                <StepRail row={row} />
              </div>
              <div className="video-card-side">
                <Button type="primary" onClick={(event) => { event.stopPropagation(); runNextStep(row) }}>{step.label}</Button>
                <small>{step.hint}</small>
                <Dropdown
                  trigger={['click']}
                  menu={{
                    items: [
                      ...(row.video_count > 0 ? [{ key: 'extract', label: '重新生成图片' }] : []),
                      ...(row.latest_batch_id ? [{ key: 'review', label: '进入图片筛选' }] : []),
                      ...(row.asset_names.length ? [{ key: 'detail', label: '查看文件清单' }] : []),
                      { type: 'divider' as const },
                      { key: 'delete', label: '删除这组素材', danger: true },
                    ],
                    onClick: ({ key, domEvent }) => {
                      domEvent.stopPropagation()
                      if (key === 'extract') openExtract(row)
                      if (key === 'review' && row.latest_batch_id) {
                        onNavigate('review', { search: reviewHandoffSearch(row.latest_batch_id) })
                      }
                      if (key === 'detail') setDetailId(row.id)
                      if (key === 'delete') setDeleteTarget(row)
                    },
                  }}
                >
                  <Button size="small" icon={<MoreHorizontal size={15} />} aria-label={`管理 ${row.id}`} onClick={(event) => event.stopPropagation()} />
                </Dropdown>
              </div>
            </article>
          })}
          {!visible.length ? <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="没有匹配的素材组" /> : null}
        </div> : null}
        <div className="video-pagination" aria-label="分页">
          <span>共 {total} 条</span>
          <div>
            <Button disabled={page <= 1 || loading} onClick={() => { requestGate.current.invalidate(); setPage((value) => value - 1) }}>上一页</Button>
            <span className="video-page-number">{page} / {Math.max(1, Math.ceil(total / 12))}</span>
            <Button disabled={page * 12 >= total || loading} onClick={() => { requestGate.current.invalidate(); setPage((value) => value + 1) }}>下一页</Button>
          </div>
        </div>
      </section>

      <Drawer
        className="video-detail-drawer"
        width={isMobile ? '100%' : 'min(640px, calc(100vw - 32px))'}
        open={Boolean(detailId)}
        onClose={() => setDetailId(null)}
        title={detailRow ? <div className="video-detail-title">
          <div>
            <strong>{taskName(detailRow.task_id)}</strong>
            <code>{detailRow.id}</code>
          </div>
          {detailStage ? <Tag color={collectionStageColor[detailStage]}>{collectionStageLabel[detailStage]}</Tag> : null}
        </div> : '素材组'}
        extra={detailRow ? <Space>
          {detailRow.video_count > 0
            ? <Button icon={<RefreshCw size={14} />} onClick={() => openExtract(detailRow)}>重新生成</Button>
            : null}
          <Button danger icon={<Trash2 size={14} />} onClick={() => setDeleteTarget(detailRow)}>删除</Button>
        </Space> : null}
      >
        {detailLoading ? <Skeleton active paragraph={{ rows: 8 }} /> : null}
        {detailError ? <Alert type="error" showIcon message="读取素材组失败" description={detailError} action={<Button size="small" onClick={() => void refreshDetail()}>重试</Button>} /> : null}
        {!detailLoading && detail && detailRow ? <div className="video-detail">
          <div className="task-detail-summary">
            <div><span>文件</span><strong>{detail.asset_total}</strong><small>{formatBytes(detailRow.total_size_bytes)}</small></div>
            <div><span>图片</span><strong>{detailRow.frame_total}</strong><small>{detailRow.frame_batches} 个图片批次</small></div>
            <div><span>筛选保留</span><strong>{detailRow.frame_selected}</strong><small>排除 {detailRow.frame_rejected} · 待筛 {detailRow.frame_candidate}</small></div>
            <div><span>标注完成</span><strong>{Math.min(detailRow.annotation_annotated + detailRow.annotation_reviewed, detailRow.frame_selected)}</strong><small>审核 {detailRow.annotation_reviewed} 张</small></div>
          </div>

          {detailStep ? <div className="task-detail-next">
            <div>
              <span>下一步</span>
              <strong>{detailStep.label}</strong>
              <small>{detailStep.hint}</small>
            </div>
            <Button type="primary" onClick={() => runNextStep(detailRow)}>{detailStep.label}</Button>
          </div> : null}

          {detail.preview_frame_ids.length ? <section className="video-detail-section">
            <h4>图片预览 <small>{detailRow.frame_total} 张中最近的 8 张</small></h4>
            <div className="video-preview-grid">
              {detail.preview_frame_ids.map((frameId) => <AssetThumb key={frameId} frameId={frameId} className="video-preview-thumb" />)}
            </div>
          </section> : null}

          <section className="video-detail-section">
            <h4>文件清单 <small>{detail.asset_total} 个</small></h4>
            {detail.assets.length ? <div className="video-asset-list">
              {detail.assets.map((asset) => <div key={asset.id} className="video-asset-row">
                <AssetThumb frameId={asset.preview_frame_id} kind={asset.kind} />
                <div>
                  <strong title={asset.original_name}>{asset.original_name}</strong>
                  <small>{asset.kind === 'video' ? '视频' : '图片'} · {formatBytes(asset.size_bytes)}</small>
                </div>
              </div>)}
            </div> : <p className="video-muted">这一组还没有文件。</p>}
            {detail.asset_total > detail.assets.length ? <Button size="small" loading={detailLoadingMore} onClick={() => void loadMoreAssets()}>
              加载更多（还有 {detail.asset_total - detail.assets.length} 个）
            </Button> : null}
          </section>

          <section className="video-detail-section">
            <h4>图片批次 <small>每次生成图片都会新建一批</small></h4>
            {detail.batches.length ? <div className="video-batch-list">
              {detail.batches.map((batch) => <div key={batch.id} className="video-batch-row">
                <div>
                  <strong>{batch.id}</strong>
                  <small>{dayjs(batch.created_at).format('YYYY-MM-DD HH:mm')} · {batch.frame_total} 张 · 保留 {batch.frame_selected} · 排除 {batch.frame_rejected} · 待筛 {batch.frame_candidate}</small>
                  {batchExtractSummary(batch) ? <small>{batchExtractSummary(batch)}</small> : null}
                </div>
                <Button size="small" onClick={() => onNavigate('review', { search: reviewHandoffSearch(batch.id) })}>进入筛选</Button>
              </div>)}
            </div> : <p className="video-muted">还没生成图片。视频需要先生成图片，图片导入的素材已经直接可用。</p>}
          </section>
        </div> : null}
      </Drawer>

      <Modal
        className="image-upload-modal"
        title="上传素材"
        open={uploadOpen}
        confirmLoading={uploading}
        okText={uploading
          ? (uploadMode === 'image' ? '正在导入' : '正在上传')
          : (uploadMode === 'image'
            ? '导入图片'
            : (uploadAutoExtract !== false ? '上传并生成图片' : '只上传视频'))}
        okButtonProps={{ disabled: uploadFiles.length === 0 }}
        closable={!uploading}
        maskClosable={!uploading}
        onCancel={() => {
          if (uploading) return
          setUploadOpen(false)
          setUploadFiles([])
          setUploadProgress(0)
          setUploadError('')
        }}
        onOk={() => void submitUpload()}
        destroyOnHidden
        width={560}
      >
        <Form form={uploadForm} layout="vertical">
          <Form.Item name="task_id" label="这些素材用于哪个任务" rules={[{ required: true, message: '先选择任务' }]} extra="任务决定可以标注哪些类别；拿不准就选最近在做的那一个。">
            <Select
              placeholder="选择任务"
              options={tasks.map((task) => ({
                value: task.id,
                label: `${taskDisplayName(task)} · ${task.task_type === 'detect' ? '检测' : '分割'}`,
              }))}
            />
          </Form.Item>
          <Form.Item label="素材类型">
            <Radio.Group
              value={uploadMode}
              onChange={(event) => { setUploadMode(event.target.value as UploadMode); setUploadFiles([]) }}
              disabled={uploading}
            >
              <Radio.Button value="video"><FileVideo size={14} /> 视频</Radio.Button>
              <Radio.Button value="image"><FileImage size={14} /> 图片</Radio.Button>
            </Radio.Group>
            <p className="video-modal-hint" style={{ margin: '8px 0 0' }}>
              {uploadMode === 'image'
                ? '图片直接成为待标注素材，不需要筛选。原文件按原样归档。'
                : '视频先归档，再按间隔截成图片；原视频不会被修改，可以反复重新生成。'}
            </p>
          </Form.Item>
          <Form.Item
            label={uploadMode === 'image' ? '图片文件' : '视频文件'}
            required
            extra={uploadMode === 'image' ? IMAGE_UPLOAD_GUIDANCE : '支持 MP4、AVI、MOV、MKV、M4V，一次最多 50 个；单个请求总计不超过 20 GB。'}
          >
            <AntUpload.Dragger
              multiple
              maxCount={uploadMode === 'image' ? 500 : 50}
              accept={uploadMode === 'image' ? '.jpg,.jpeg,.png,.bmp,.webp,.tif,.tiff,image/*' : '.mp4,.avi,.mov,.mkv,.m4v,video/*'}
              beforeUpload={() => false}
              disabled={uploading}
              fileList={uploadFiles.map((file, index) => ({ uid: `${index}-${file.name}-${file.size}`, name: file.name, size: file.size, status: 'done', originFileObj: file } as never))}
              onChange={({ fileList: next }) => {
                const files = next.map((item) => item.originFileObj).filter(Boolean) as File[]
                const partition = uploadMode === 'image' ? partitionImageUploads(files) : { accepted: files, failures: [] }
                if (partition.failures.length) showImageSelectionFailures(partition.failures)
                const limit = uploadLimitError(partition.accepted, uploadMode)
                if (limit) message.error(limit)
                else setUploadFiles(partition.accepted)
              }}
              onRemove={(file) => {
                setUploadFiles((items) => items.filter((item) => item.name !== file.name))
                return true
              }}
            >
              <p className="ant-upload-drag-icon">{uploadMode === 'image' ? <FileImage size={36} /> : <FileVideo size={36} />}</p>
              <p>拖入{uploadMode === 'image' ? '图片' : '视频'}，或点击选择</p>
              <p className="ant-upload-hint">{uploadMode === 'image' ? '导入后直接可以标注，不用等生成图片' : '上传后自动归档，接着可以生成图片'}</p>
            </AntUpload.Dragger>
          </Form.Item>
          {uploadMode === 'video' ? <Form.Item
            name="collection_id"
            label={<Space size={4}>素材组名称（可不填）<Tooltip title="这是素材组的系统标识，用于目录和接口。留空会按任务标识加时间自动生成。"><CircleHelp size={14} /></Tooltip></Space>}
            extra={`留空自动生成：${suggestCollectionId(uploadTaskId || tasks[0]?.id || 'batch')}`}
          >
            <Input placeholder="例如 line-a-20261120" />
          </Form.Item> : null}
          {uploadMode === 'video' ? <div className="frame-extract-form">
            <Form.Item name="autoExtract" valuePropName="checked">
              <Checkbox>上传完成后立即生成图片</Checkbox>
            </Form.Item>
            {uploadAutoExtract !== false ? <>
              <Row gutter={12}>
                <Col span={12}>
                  <Form.Item name="interval" label="每隔多少秒截一张" extra={uploadInterval ? intervalFrameHint(uploadInterval) : undefined}>
                    <InputNumber min={0.1} max={60} step={0.5} addonAfter="秒" style={{ width: '100%' }} />
                  </Form.Item>
                </Col>
                <Col span={12}>
                  <Form.Item name="quality" label={<Space size={4}>图片画质<Tooltip title="推荐 90–95。调低更省空间，但模糊和小目标可能受影响。"><CircleHelp size={14} /></Tooltip></Space>}>
                    <InputNumber min={1} max={100} style={{ width: '100%' }} />
                  </Form.Item>
                </Col>
              </Row>
              <Row gutter={12}>
                <Col span={12}>
                  <Form.Item name="startSeconds" label="从第几秒开始（可不填）">
                    <InputNumber min={0} step={0.5} addonAfter="秒" style={{ width: '100%' }} placeholder="从头开始" />
                  </Form.Item>
                </Col>
                <Col span={12}>
                  <Form.Item name="endSeconds" label="到第几秒结束（可不填）">
                    <InputNumber min={0.1} step={0.5} addonAfter="秒" style={{ width: '100%' }} placeholder="一直到结尾" />
                  </Form.Item>
                </Col>
              </Row>
              <Form.Item name="maxFrames" label="每个视频最多抽几张（可不填）" extra="长视频建议填上，避免一次生成几千张待筛图片。">
                <InputNumber min={1} step={10} precision={0} style={{ width: '100%' }} placeholder="不限" />
              </Form.Item>
            </> : null}
          </div> : null}
          {uploadMode === 'image' ? <ImageUploadStatus files={uploadFiles} uploading={uploading} percent={uploadProgress} phase={uploadPhase} error={uploadError} /> : <>{uploading && <><Progress percent={uploadProgress} status="active" /><p aria-live="polite">{uploadPhase === 'renewing' ? '登录凭证已过期，正在续期并重新上传…' : uploadPhase === 'processing' ? '上传完成，正在提交后台处理，请稍候' : `正在上传 ${uploadProgress}%`}</p></>}{uploadError && <Alert type="error" showIcon message="上传失败" description={uploadError} />}</>}
        </Form>
      </Modal>

      <Modal
        title={extractTarget ? `生成图片：${taskName(extractTarget.task_id)}` : '生成图片'}
        open={Boolean(extractTarget)}
        confirmLoading={extracting}
        okText="开始生成"
        onCancel={() => setExtractTarget(null)}
        onOk={() => void submitExtract()}
        destroyOnHidden
      >
        <p className="video-modal-hint">
          系统会按固定间隔把每个视频截成图片。间隔越小图片越多、标注越慢；1 秒适合一般目标，画面变化快时用 0.5 秒。
        </p>
        <Form form={extractForm} layout="vertical">
          <Form.Item name="interval" label="每隔多少秒截一张" rules={[{ required: true, message: '填写截取间隔' }]} extra={extractInterval ? intervalFrameHint(extractInterval) : undefined}>
            <InputNumber min={0.1} max={60} step={0.5} style={{ width: '100%' }} addonAfter="秒" />
          </Form.Item>
          <Row gutter={12}>
            <Col span={12}>
              <Form.Item name="startSeconds" label="从第几秒开始（可不填）">
                <InputNumber min={0} step={0.5} addonAfter="秒" style={{ width: '100%' }} placeholder="从头开始" />
              </Form.Item>
            </Col>
            <Col span={12}>
              <Form.Item name="endSeconds" label="到第几秒结束（可不填）">
                <InputNumber min={0.1} step={0.5} addonAfter="秒" style={{ width: '100%' }} placeholder="一直到结尾" />
              </Form.Item>
            </Col>
          </Row>
          <Form.Item name="maxFrames" label="每个视频最多抽几张（可不填）" extra="长视频建议填上，避免一次生成几千张待筛图片。">
            <InputNumber min={1} step={10} precision={0} style={{ width: '100%' }} placeholder="不限" />
          </Form.Item>
          <Form.Item name="quality" label={<Space size={4}>图片画质<Tooltip title="推荐 90–95。调低更省空间，但模糊和小目标可能受影响。"><CircleHelp size={14} /></Tooltip></Space>}>
            <InputNumber min={1} max={100} style={{ width: '100%' }} />
          </Form.Item>
        </Form>
      </Modal>

      <Modal
        title={deleteTarget ? `删除素材组「${deleteTarget.id}」` : '删除素材组'}
        open={Boolean(deleteTarget)}
        onCancel={() => setDeleteTarget(null)}
        footer={null}
        destroyOnHidden
      >
        {deleteTarget ? <>
          <Alert type="warning" showIcon message={deleteCollectionWarning(deleteTarget)} />
          <div className="video-delete-options">
            <div>
              <strong>仅删除记录</strong>
              <small>视频文件和图片都保留，只是这组素材不再显示。</small>
              <Button onClick={() => void submitDelete('record')} loading={deleting}>仅删除记录</Button>
            </div>
            <div>
              <strong>删除记录和原始文件</strong>
              <small>上传的视频文件一起删掉；已经生成的图片和标注保留。</small>
              <Button danger onClick={() => void submitDelete('artifacts')} loading={deleting}>删除原始文件</Button>
            </div>
            <div>
              <strong>级联删除全部</strong>
              <small>视频、生成的图片和这些图片上的标注全部删除，无法恢复。</small>
              <Button danger type="primary" icon={<Trash2 size={14} />} onClick={() => void submitDelete('cascade')} loading={deleting}>全部删除</Button>
            </div>
          </div>
        </> : null}
      </Modal>
    </div>
  )
}
