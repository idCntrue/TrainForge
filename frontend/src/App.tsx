import { formatBeijingDateTime, parseServerTime } from './time'
import { DUPLICATE_PAGE_SIZE, duplicateDisplayState, visibleDuplicateGroups } from './pages/review/duplicatePresentation'
import './pages/review/reviewDuplicates.css'
import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Alert,
  Badge,
  Button,
  Card,
  Checkbox,
  Col,
  Descriptions,
  Divider,
  Drawer,
  Dropdown,
  Empty,
  Form,
  Input,
  InputNumber,
  Layout,
  Modal,
  Pagination,
  Progress,
  Row,
  Select,
  Skeleton,
  Slider,
  Space,
  Spin,
  Table,
  Tabs,
  Tag,
  Tooltip,
  Upload as AntUpload,
  message,
} from 'antd'
import type { ColumnsType } from 'antd/es/table'
import {
  Activity,
  ArrowRight,
  Box,
  Boxes,
  Check,
  Database,
  Download,
  Eye,
  FlaskConical,
  FolderArchive,
  Gauge,
  HardDrive,
  Images,
  MessageSquareText,
  MoreHorizontal,
  PencilRuler,
  RefreshCw,
  ScanSearch,
  Server,
  Upload,
  Video,
  Trash2,
  X,
} from 'lucide-react'
import dayjs from 'dayjs'
import { pathForView, sectionLabelForView, viewFromPath, type ViewKey } from './navigation'
import { useAuth } from './auth/AuthContext'
import { navigationDecision } from './navigationGuard'
import { historyTravel } from './navigationHistory'
import { applyBulkStatus, effectiveFrameStatus, selectFrameRange, type ReviewStatusFilter } from './pages/review/bulkSelection'
import { formatRecycleBytes, formatRecycleExpiry, recyclePurgeConfirmation, recycleTrashConfirmation, rejectedPurgeConfirmation, rejectedPurgeTooltip } from './pages/review/frameRecyclePresentation'
import { formatReleaseSplit } from './pages/datasets/releaseSplit'
import { formatDatasetReleaseLabel } from './pages/datasets/datasetReleasePresentation'
import DatasetTreeTable from './pages/datasets/DatasetTreeTable'
import { ReleaseCoverage } from './pages/datasets/ClassCoverage'
import { taskDisplayName, taskOptionLabel, taskQualifiedName } from './taskPresentation'
import { IMAGE_UPLOAD_GUIDANCE, partitionImageUploads, uploadLimitError } from './uploadPolicy'
import { parseReviewUrlState, reviewUrlSearch } from './pages/review/reviewUrlState'
import { reviewStatusLabel } from './pages/review/reviewStatusPresentation'
import { ReviewFrameImage } from './pages/review/ReviewFrameImage'
import { annotationHandoffSearch, createReviewSaveLock, resolveReviewTaskId, reviewHandoffSearch, saveAndHandoff, type WorkflowNavigate, type WorkflowNavigationOptions } from './workflowHandoff'
import { createRequestId } from './requestId'
import ChangePasswordModal from './components/ChangePasswordModal'
import FeedbackBoard from './pages/feedback/FeedbackBoard'
import { showImageImportFailures, showImageSelectionFailures } from './components/ImageImportFailures'
import { ImageImportBatchError, imageImportFailures } from './api'
import type { UploadPhase } from './api'
import { ImageUploadStatus } from './components/ImageUploadStatus'
import { SideDock } from './components/SideDock'
import { MobileBottomNavigation } from './components/mobile/MobileBottomNavigation'
import { MobileRecordCard } from './components/mobile/MobileRecordCard'
import { dashboardDataFromOverview } from './platform/apiPlatformRepository'
import { useMobileViewport } from './responsive/useMobileViewport'
import { useTrainingRunNotifications } from './pages/platform/training/useTrainingRunNotifications'
import {
  api,
  type DashboardSummary,
  type DatasetComparisonSample,
  type DatasetReleaseComparison,
  type DatasetReleaseSummary,
  type DatasetReconciliationFinding,
  type FrameAssetSummary,
  type HealthStatus,
  type LabelModelApiResponse,
  type PrelabelStatsApiResponse,
  type JobStatus,
  type TaskSummary,
  type VideoCollectionSummary,
  type WorkspaceOverview,
  type DuplicateGroupSummary,
  type RecycledFrameSummary,
  type RecycleBinSummary,
  type RejectedFramesSummary,
} from './api'

const { Header, Content } = Layout

const PlatformDashboardPage = lazy(() => import('./pages/platform/DashboardPage'))
const TrainingPage = lazy(() => import('./pages/platform/TrainingPage'))
const ModelsPage = lazy(() => import('./pages/platform/ModelsPage'))
const EvaluationPage = lazy(() => import('./pages/platform/EvaluationPage'))
const HardExamplesPage = lazy(() => import('./pages/platform/HardExamplesPage'))
const InferencePage = lazy(() => import('./pages/platform/InferencePage'))
const DeliveryReportPage = lazy(() => import('./pages/platform/DeliveryReportPage'))
const AiConnectionsPage = lazy(() => import('./pages/platform/AiConnectionsPage'))
const AnnotationPage = lazy(() => import('./pages/annotation/AnnotationPage'))
const HelpCenterPage = lazy(() => import('./pages/help/HelpCenterPage'))
const UserManagementPage = lazy(() => import('./pages/admin/UserManagementPage'))
const SystemPage = lazy(() => import('./pages/platform/SystemPage'))
const TasksPage = lazy(() => import('./pages/tasks/TasksPage'))
const VideosPage = lazy(() => import('./pages/videos/VideosPage'))

const JOB_POLL_TIMEOUT_MS = 30 * 60_000

/** Wait for a background job, but never forever: a stuck job must surface an error. */
async function waitForJob(jobId: string): Promise<void> {
  const deadline = Date.now() + JOB_POLL_TIMEOUT_MS
  for (;;) {
    const job = await api.getJobStatus(jobId)
    if (job.status === 'completed') return
    if (job.status === 'cancelled') throw new Error(job.message || '后台任务已取消')
    if (job.status === 'failed') throw new Error(job.message)
    if (Date.now() > deadline) {
      throw new Error('后台任务超过 30 分钟仍未结束，请到任务面板查看结果')
    }
    await new Promise((resolve) => window.setTimeout(resolve, 800))
  }
}

const formatBytes = (value: number) => {
  if (value < 1024) return `${value} B`
  if (value < 1024 ** 2) return `${(value / 1024).toFixed(1)} KB`
  if (value < 1024 ** 3) return `${(value / 1024 ** 2).toFixed(1)} MB`
  return `${(value / 1024 ** 3).toFixed(1)} GB`
}

type NavigationGuardRegistration = {
  pendingCount: number
  busy?: boolean
  save: () => Promise<void>
  discard: () => void
}

function App() {
  const isMobile = useMobileViewport()
  const { user, logout } = useAuth()
  const [view, setView] = useState<ViewKey>(() => viewFromPath(window.location.pathname))
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [summary, setSummary] = useState<DashboardSummary | null>(null)
  const [overview, setOverview] = useState<WorkspaceOverview | null>(null)
  const [tasks, setTasks] = useState<TaskSummary[]>([])
  const [collections, setCollections] = useState<VideoCollectionSummary[]>([])
  const [releases, setReleases] = useState<DatasetReleaseSummary[]>([])
  const [health, setHealth] = useState<HealthStatus | null>(null)
  const navigationGuard = useRef<NavigationGuardRegistration | null>(null)
  const viewRef = useRef(view)
  const historyPositionRef = useRef<number>(Number.isInteger(window.history.state?.position) ? window.history.state.position : 0)
  const pendingHistoryTravel = useRef<{ targetView: ViewKey; targetPosition: number; resumeDelta: number } | null>(null)
  const allowHistoryTravel = useRef(false)
  const lastReviewSearch = useRef(view === 'review' ? window.location.search : '')

  // Global Job Progress state
  const [activeJobId, setActiveJobId] = useState<string | null>(null)
  const [jobStatus, setJobStatus] = useState<JobStatus | null>(null)
  // Only batch prelabel can be cancelled (the backend holds one run at a time),
  // so its run id is kept next to the job id to enable that button.
  const [activePrelabelRunId, setActivePrelabelRunId] = useState<string | null>(null)
  const [passwordOpen, setPasswordOpen] = useState(false)
  const [feedbackOpen, setFeedbackOpen] = useState(false)
  const [feedbackUnread, setFeedbackUnread] = useState(0)
  const syncFeedbackUnread = useCallback((count: number) => setFeedbackUnread(count), [])

  // One aggregate request instead of the five this shell used to fire on its
  // own (plus the four the dashboard page fired again). On a link with ~70 ms
  // round trips those round trips alone were most of the perceived load time.
  const load = async () => {
    setLoading(true)
    setError('')
    try {
      const next = await api.workspaceOverview()
      setOverview(next)
      setSummary(next.summary)
      setTasks(next.tasks)
      setCollections(next.collections.items)
      setReleases(next.releases.items)
      setHealth(next.health)
      setFeedbackUnread(next.feedback?.unread ?? 0)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '无法连接后端服务')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    void load()
  }, [])

  const refreshHealth = useCallback(async () => {
    try {
      setHealth(await api.health())
    } catch {
      setHealth(null)
    }
  }, [])

  useEffect(() => {
    if (view === 'system') void refreshHealth()
  }, [view, refreshHealth])

  const commitNavigation = useCallback((nextView: ViewKey, options: boolean | WorkflowNavigationOptions = false) => {
    if (viewRef.current === 'review') lastReviewSearch.current = window.location.search
    const replace = typeof options === 'boolean' && options
    const search = typeof options === 'object' ? options.search : nextView === 'review' ? lastReviewSearch.current : ''
    const path = pathForView(nextView) + search
    if (replace) window.history.replaceState({ view: nextView, position: historyPositionRef.current }, '', path)
    else {
      historyPositionRef.current += 1
      window.history.pushState({ view: nextView, position: historyPositionRef.current }, '', path)
    }
    viewRef.current = nextView
    setView(nextView)
  }, [])

  const navigate = useCallback((nextView: ViewKey, options: boolean | WorkflowNavigationOptions = false) => {
    const guard = navigationGuard.current
    if (guard?.busy) {
      message.info('正在保存筛选，请等待保存完成。')
      return
    }
    const decision = navigationDecision(guard?.pendingCount ?? 0, viewRef.current, nextView)
    if (decision === 'stay') return
    if (decision === 'navigate' || !guard) {
      commitNavigation(nextView, options)
      return
    }

    let dialog: ReturnType<typeof Modal.confirm>
    dialog = Modal.confirm({
      title: '存在未保存的筛选修改',
      content: <div><p>当前有 {guard.pendingCount} 项图片状态尚未同步到数据库。</p><Button danger type="link" onClick={() => { guard.discard(); dialog.destroy(); commitNavigation(nextView, options) }}>放弃修改并离开</Button></div>,
      okText: '保存并离开',
      cancelText: '继续编辑',
      onOk: async () => { await guard.save(); commitNavigation(nextView, options) },
    })
  }, [commitNavigation])

  // Training finishes from the shell, not the training page, so the notice
  // reaches the user wherever they are in the app.
  const openTrainingPage = useCallback(() => navigate('training'), [navigate])
  useTrainingRunNotifications(openTrainingPage)

  useEffect(() => {
    const initialView = viewFromPath(window.location.pathname)
    window.history.replaceState(
      { ...window.history.state, view: initialView, position: historyPositionRef.current },
      '',
      window.location.pathname === '/' ? pathForView('dashboard') : `${window.location.pathname}${window.location.search}`,
    )
    const onPopState = () => {
      const target = viewFromPath(window.location.pathname)
      const targetPosition = Number.isInteger(window.history.state?.position) ? window.history.state.position as number : undefined
      if (allowHistoryTravel.current) {
        allowHistoryTravel.current = false
        if (targetPosition != null) historyPositionRef.current = targetPosition
        viewRef.current = target
        setView(target)
        return
      }
      const pending = pendingHistoryTravel.current
      if (pending && targetPosition === historyPositionRef.current) {
        pendingHistoryTravel.current = null
        const guard = navigationGuard.current
        if (!guard) return
        let dialog: ReturnType<typeof Modal.confirm>
        const resume = () => { allowHistoryTravel.current = true; window.history.go(pending.resumeDelta) }
        dialog = Modal.confirm({
          title: '存在未保存的筛选修改',
          content: <div><p>当前有 {guard.pendingCount} 项图片状态尚未同步到数据库。</p><Button danger type="link" onClick={() => { guard.discard(); dialog.destroy(); resume() }}>放弃修改并离开</Button></div>,
          okText: '保存并离开',
          cancelText: '继续编辑',
          onOk: async () => { await guard.save(); resume() },
        })
        return
      }
      const travel = historyTravel(historyPositionRef.current, targetPosition)
      if (navigationGuard.current?.busy && travel && targetPosition != null) {
        allowHistoryTravel.current = true
        window.history.go(travel.restoreDelta)
        return
      }
      if ((navigationGuard.current?.pendingCount ?? 0) > 0 && target !== viewRef.current && travel && targetPosition != null) {
        pendingHistoryTravel.current = { targetView: target, targetPosition, resumeDelta: travel.resumeDelta }
        window.history.go(travel.restoreDelta)
        return
      }
      if (targetPosition != null) historyPositionRef.current = targetPosition
      viewRef.current = target
      setView(target)
    }
    window.addEventListener('popstate', onPopState)
    return () => window.removeEventListener('popstate', onPopState)
  }, [navigate])

  useEffect(() => {
    const onBeforeUnload = (event: BeforeUnloadEvent) => {
      if (!navigationGuard.current?.busy && (navigationGuard.current?.pendingCount ?? 0) === 0) return
      event.preventDefault()
      event.returnValue = ''
    }
    window.addEventListener('beforeunload', onBeforeUnload)
    return () => window.removeEventListener('beforeunload', onBeforeUnload)
  }, [])

  // Poll background job if active
  useEffect(() => {
    if (!activeJobId) return
    let cancelled = false
    let timer: number | undefined
    const poll = async () => {
      try {
        const status = await api.getJobStatus(activeJobId)
        if (cancelled) return
        setJobStatus(status)
        if (status.status === 'completed' || status.status === 'failed' || status.status === 'cancelled') {
          setActiveJobId(null)
          setActivePrelabelRunId(null)
          if (status.status === 'completed') {
            message.success('后台任务执行成功！')
          } else if (status.status === 'cancelled') {
            message.info(`已取消：${status.message}`)
          } else {
            message.error(`任务失败：${status.message}`)
          }
          void load()
        } else {
          timer = window.setTimeout(poll, 1500)
        }
      } catch (e) {
        if (cancelled) return
        setActiveJobId(null)
        setJobStatus(null)
        message.error('无法轮询后台任务 status')
      }
    }
    void poll()
    return () => {
      cancelled = true
      if (timer !== undefined) clearTimeout(timer)
    }
  }, [activeJobId])

  const cancelPrelabel = async () => {
    if (!activePrelabelRunId) return
    try {
      // The poll above turns the run into "cancelled" once the runner exits;
      // this only asks for it, so tell the user the stop is in progress.
      await api.cancelPrelabelRun(activePrelabelRunId)
      message.info('正在取消预标注，等待推理进程退出…')
    } catch (error) {
      message.error(error instanceof Error ? error.message : '取消预标注失败')
    }
  }

  return (
    <Layout className="app-shell">
      <SideDock
        activeView={view}
        onNavigate={navigate}
        role={user?.role}
        healthOk={health?.status === 'ok'}
      />
      <Layout>
        <Header className="topbar">
          <div className="topbar-identity">
            <div className="brand-mark">TF</div>
            <div className="brand-copy">
              <strong>TrainForge</strong>
              <span>模型工程平台</span>
            </div>
            <span className="topbar-divider" aria-hidden="true" />
            <span className="topbar-section">{sectionLabelForView(view)}</span>
          </div>
          <Space>
            {jobStatus && activeJobId && (
              <div className="pipeline-running-mini" style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12 }}>
                <Spin size="small" />
                <span>{jobStatus.message} ({jobStatus.progress}%)</span>
                <Progress percent={Math.round(jobStatus.progress)} size="small" style={{ width: 80, margin: 0 }} />
              </div>
            )}
            <Tooltip title="版本留言板">
              <Badge count={feedbackUnread} size="small" offset={[-2, 2]}>
                <Button icon={<MessageSquareText size={17} />} onClick={() => setFeedbackOpen(true)}>
                  <span className="topbar-feedback-label">留言板</span>
                </Button>
              </Badge>
            </Tooltip>
            <Tooltip title="刷新全部数据">
              <Button icon={<RefreshCw size={17} />} onClick={() => void load()} loading={loading} />
            </Tooltip>
            <Dropdown
              menu={{
                items: [
                  {
                    key: 'password',
                    label: '修改密码',
                    onClick: () => setPasswordOpen(true),
                  },
                  {
                    key: 'logout',
                    label: '退出登录',
                    onClick: () => void logout(),
                  },
                ],
              }}
            >
              <Button type="text" className="topbar-user">
                <Space size={6}>
                  <span>{user?.display_name || user?.username}</span>
                  {user?.role === 'super_admin' && <Tag color="gold">超管</Tag>}
                </Space>
              </Button>
            </Dropdown>
          </Space>
        </Header>
        <Content className="content">
          {error && <Alert type="error" showIcon message="服务连接失败" description={error} style={{ marginBottom: 16 }} />}
          {jobStatus && (jobStatus.status === 'running' || jobStatus.status === 'pending') && (
            <div className="job-progress-wrapper">
              <div className="job-progress-header">
                <span>后台正在执行操作：{jobStatus.message}</span>
                <Space>
                  {activePrelabelRunId && <Button size="small" danger onClick={() => void cancelPrelabel()}>取消预标注</Button>}
                  <Tag color="processing">{jobStatus.status.toUpperCase()}</Tag>
                </Space>
              </div>
              <Progress percent={Math.round(jobStatus.progress)} status="active" />
            </div>
          )}
          {loading && !summary ? (
            <Skeleton active paragraph={{ rows: 8 }} />
          ) : (
            <View
              view={view}
              overview={overview}
              summary={summary}
              tasks={tasks}
              collections={collections}
              releases={releases}
              health={health}
              onNavigate={navigate}
              onNavigationGuardChange={(guard) => { navigationGuard.current = guard }}
              onJobStarted={(jobId, prelabelRunId) => { setActiveJobId(jobId); setActivePrelabelRunId(prelabelRunId ?? null) }}
              refreshDashboard={() => void load()}
              refreshHealth={refreshHealth}
            />
          )}
        </Content>
      </Layout>
      {isMobile && <MobileBottomNavigation activeView={view} onNavigate={navigate} />}
      <ChangePasswordModal open={passwordOpen} onClose={() => setPasswordOpen(false)} />
      <FeedbackBoard
        open={feedbackOpen}
        onClose={() => setFeedbackOpen(false)}
        onUnreadChange={syncFeedbackUnread}
      />
    </Layout>
  )
}

function View(props: {
  view: ViewKey
  overview: WorkspaceOverview | null
  summary: DashboardSummary | null
  tasks: TaskSummary[]
  collections: VideoCollectionSummary[]
  releases: DatasetReleaseSummary[]
  health: HealthStatus | null
  onNavigate: WorkflowNavigate
  onNavigationGuardChange: (guard: NavigationGuardRegistration | null) => void
  onJobStarted: (jobId: string, prelabelRunId?: string) => void
  refreshDashboard: () => void
  refreshHealth: () => void
}) {
  const { user } = useAuth()
  if (props.view === 'dashboard') return <Suspense fallback={<Skeleton active paragraph={{ rows: 8 }} />}><PlatformDashboardPage onNavigate={props.onNavigate} initialData={props.overview ? dashboardDataFromOverview(props.overview) : undefined} /></Suspense>
  if (props.view === 'training') return <Suspense fallback={<Skeleton active paragraph={{ rows: 8 }} />}><TrainingPage /></Suspense>
  if (props.view === 'models') return <Suspense fallback={<Skeleton active paragraph={{ rows: 8 }} />}><ModelsPage /></Suspense>
  if (props.view === 'evaluation') return <Suspense fallback={<Skeleton active paragraph={{ rows: 8 }} />}><EvaluationPage onNavigate={props.onNavigate} /></Suspense>
  if (props.view === 'hard-examples') return <Suspense fallback={<Skeleton active paragraph={{ rows: 8 }} />}><HardExamplesPage onNavigate={props.onNavigate} /></Suspense>
  if (props.view === 'inference') return <Suspense fallback={<Skeleton active paragraph={{ rows: 8 }} />}><InferencePage /></Suspense>
  if (props.view === 'report') return <Suspense fallback={<Skeleton active paragraph={{ rows: 8 }} />}><DeliveryReportPage /></Suspense>
  if (props.view === 'annotation') return <Suspense fallback={<Skeleton active paragraph={{ rows: 8 }} />}><AnnotationPage tasks={props.tasks} onNavigate={props.onNavigate} refreshDashboard={props.refreshDashboard} /></Suspense>
  if (props.view === 'ai') return <Suspense fallback={<Skeleton active paragraph={{ rows: 8 }} />}><AiConnectionsPage /></Suspense>
  if (props.view === 'help') return <Suspense fallback={<Skeleton active paragraph={{ rows: 8 }} />}><HelpCenterPage /></Suspense>
  if (props.view === 'users') {
    if (user?.role !== 'super_admin') {
      return <Alert type="warning" showIcon message="仅超级管理员可访问用户管理" />
    }
    return <Suspense fallback={<Skeleton active paragraph={{ rows: 8 }} />}><UserManagementPage /></Suspense>
  }
  if (props.view === 'tasks') return <Suspense fallback={<Skeleton active paragraph={{ rows: 8 }} />}><TasksPage onNavigate={props.onNavigate} refreshDashboard={props.refreshDashboard} /></Suspense>
  if (props.view === 'videos') {
    return (
      <Suspense fallback={<Skeleton active paragraph={{ rows: 8 }} />}>
        <VideosPage
          tasks={props.tasks}
          onNavigate={props.onNavigate}
          onJobStarted={props.onJobStarted}
          refreshDashboard={props.refreshDashboard}
        />
      </Suspense>
    )
  }
  if (props.view === 'review') {
    return (
      <ReviewWorkspace
        collections={props.collections}
        tasks={props.tasks}
        releases={props.releases}
        refreshDashboard={props.refreshDashboard}
        onNavigate={props.onNavigate}
        onNavigationGuardChange={props.onNavigationGuardChange}
        onJobStarted={props.onJobStarted}
      />
    )
  }
  if (props.view === 'datasets') return <DatasetWorkspace data={props.releases} tasks={props.tasks} refreshDashboard={props.refreshDashboard} onNavigate={props.onNavigate} />
  if (props.view === 'system') {
    return (
      <Suspense fallback={<Skeleton active paragraph={{ rows: 10 }} />}>
        <SystemPage health={props.health} onRefresh={props.refreshHealth} onNavigate={props.onNavigate} />
      </Suspense>
    )
  }
  return <Dashboard data={props.summary} releases={props.releases} />
}

function Dashboard({ data, releases }: { data: DashboardSummary | null; releases: DatasetReleaseSummary[] }) {
  const stats = useMemo(
    () => [
      { label: '业务任务', value: data?.tasks ?? 0, icon: Boxes, tone: 'green' },
      { label: '归档视频', value: data?.video_assets ?? 0, icon: Video, tone: 'blue' },
      { label: '抽帧批次', value: data?.frame_batches ?? 0, icon: FolderArchive, tone: 'amber' },
      { label: '标注导入', value: data?.annotation_exports ?? 0, icon: HardDrive, tone: 'red' },
      { label: '数据集版本', value: data?.dataset_releases ?? 0, icon: Database, tone: 'teal' },
    ],
    [data],
  )
  return (
    <div className="stack">
      <section className="stats-grid">
        {stats.map(({ label, value, icon: Icon, tone }) => (
          <div className="metric" key={label}>
            <span className={`metric-icon ${tone}`}><Icon size={21} /></span>
            <div><span>{label}</span><strong>{value}</strong></div>
          </div>
        ))}
      </section>
      <section className="workspace-grid">
        <div className="panel pipeline-panel">
          <div className="panel-heading"><div><h2>数据流水线</h2><p>当前资源分布</p></div><Tag color="green">Phase 1</Tag></div>
          <div className="pipeline">
            {[
              ['视频归档', data?.video_collections ?? 0],
              ['抽帧筛选', data?.frame_batches ?? 0],
              ['标注回导', data?.annotation_exports ?? 0],
              ['版本发布', data?.dataset_releases ?? 0],
            ].map(([label, value], index) => (
              <div className="pipeline-step" key={String(label)}>
                <span>{index + 1}</span><div><strong>{label}</strong><small>{value} 个批次</small></div>
              </div>
            ))}
          </div>
        </div>
        <div className="panel">
          <div className="panel-heading"><div><h2>最近发布</h2><p>不可变数据集版本</p></div></div>
          {releases.length ? <ReleasesTable data={releases.slice(0, 4)} compact /> : <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="暂无已发布数据集" />}
        </div>
      </section>
    </div>
  )
}


// Review Workspace (Interactive Grid & Actions)
function ReviewWorkspace(props: {
  collections: VideoCollectionSummary[]
  tasks: TaskSummary[]
  releases: DatasetReleaseSummary[]
  refreshDashboard: () => void
  onNavigate: WorkflowNavigate
  onNavigationGuardChange: (guard: NavigationGuardRegistration | null) => void
  onJobStarted: (jobId: string, prelabelRunId?: string) => void
}) {
  const [saveLock] = useState(createReviewSaveLock)
  const mounted = useRef(true)
  useEffect(() => {
    mounted.current = true
    return () => { mounted.current = false }
  }, [])
  const initialUrlState = useRef(parseReviewUrlState(window.location.search)).current
  const restoreInitialContext = useRef(Boolean(initialUrlState.batch))
  const [batches, setBatches] = useState<{ id: string; collection_id: string }[]>([])
  const [selectedBatchId, setSelectedBatchId] = useState<string | null>(initialUrlState.batch)
  const [frames, setFrames] = useState<FrameAssetSummary[]>([])
  const [duplicates, setDuplicates] = useState<DuplicateGroupSummary[]>([])
  const [duplicatesLoading, setDuplicatesLoading] = useState(false)
  const [duplicatesError, setDuplicatesError] = useState(false)
  const [duplicateLimit, setDuplicateLimit] = useState(DUPLICATE_PAGE_SIZE)
  const duplicateRequest = useRef(0)
  const loadDuplicates = async (batchId: string) => {
    const request = ++duplicateRequest.current
    setDuplicatesLoading(true); setDuplicatesError(false); setDuplicateLimit(DUPLICATE_PAGE_SIZE)
    try {
      const result = await api.getBatchDuplicates(batchId)
      if (request === duplicateRequest.current) setDuplicates(result)
    } catch {
      if (request === duplicateRequest.current) setDuplicatesError(true)
    } finally {
      if (request === duplicateRequest.current) setDuplicatesLoading(false)
    }
  }
  const [loading, setLoading] = useState(false)

  // Selections change buffer: filename -> targetStatus
  const [pendingSelections, setPendingSelections] = useState<Record<string, string>>({})
  const [selectedFrameNames, setSelectedFrameNames] = useState<string[]>([])
  const [statusFilter, setStatusFilter] = useState<ReviewStatusFilter>(initialUrlState.status)
  const [selectionAnchor, setSelectionAnchor] = useState<string | null>(null)
  const [page, setPage] = useState(initialUrlState.page)
  const [pageSize, setPageSize] = useState(60)
  const [pageTotal, setPageTotal] = useState(0)
  const [statusCounts, setStatusCounts] = useState({ candidate: 0, selected: 0, rejected: 0, duplicate: 0 })
  const [searchInput, setSearchInput] = useState(initialUrlState.search)
  const [search, setSearch] = useState(initialUrlState.search)
  const [allMatching, setAllMatching] = useState(false)
  const [excludedFrameIds, setExcludedFrameIds] = useState<string[]>([])
  const [submitting, setSubmitting] = useState(false)
  const [appendVisible, setAppendVisible] = useState(false)
  const [appendFiles, setAppendFiles] = useState<File[]>([])
  const [appendUploading, setAppendUploading] = useState(false)
  const [appendProgress, setAppendProgress] = useState(0)
  const [appendPhase, setAppendPhase] = useState<UploadPhase>('uploading')
  const [appendError, setAppendError] = useState('')
  const [appendVideoVisible, setAppendVideoVisible] = useState(false)
  const [appendVideoFiles, setAppendVideoFiles] = useState<File[]>([])
  const [appendVideoUploading, setAppendVideoUploading] = useState(false)
  const [appendVideoProgress, setAppendVideoProgress] = useState(0)
  const [appendVideoPhase, setAppendVideoPhase] = useState<UploadPhase>('uploading')
  const [appendVideoError, setAppendVideoError] = useState('')
  const [appendVideoInterval, setAppendVideoInterval] = useState(1)
  const [appendVideoQuality, setAppendVideoQuality] = useState(95)
  const [appendVideoStartSeconds, setAppendVideoStartSeconds] = useState<number | null>(null)
  const [appendVideoEndSeconds, setAppendVideoEndSeconds] = useState<number | null>(null)
  const [appendVideoMaxFrames, setAppendVideoMaxFrames] = useState<number | null>(null)
  const [recycleOpen, setRecycleOpen] = useState(false)
  const [recycleLoading, setRecycleLoading] = useState(false)
  const [recycleItems, setRecycleItems] = useState<RecycledFrameSummary[]>([])
  const [recyclePage, setRecyclePage] = useState(1)
  const [recycleTotal, setRecycleTotal] = useState(0)
  const [recycleSummary, setRecycleSummary] = useState<RecycleBinSummary>({ item_count: 0, total_bytes: 0, earliest_purge_after: null })
  const [rejectedSummary, setRejectedSummary] = useState<RejectedFramesSummary>({ count: 0, total_bytes: 0, skipped_annotated_count: 0, skipped_annotated_bytes: 0 })
  const [purgingRejected, setPurgingRejected] = useState(false)
  const [prelabelOpen, setPrelabelOpen] = useState(false)
  const [prelabelLoading, setPrelabelLoading] = useState(false)
  const [prelabelModels, setPrelabelModels] = useState<LabelModelApiResponse[]>([])
  const [prelabelModel, setPrelabelModel] = useState<string>()
  const [prelabelTaskId, setPrelabelTaskId] = useState<string>()
  const [prelabelConfidence, setPrelabelConfidence] = useState(0.25)
  const [prelabelIou, setPrelabelIou] = useState(0.7)
  const [prelabelOverwrite, setPrelabelOverwrite] = useState(false)
  const [prelabelStats, setPrelabelStats] = useState<PrelabelStatsApiResponse>()

  // Package & Import Release variables
  const [packageResult, setPackageResult] = useState<{ sha256: string; path: string; download_url: string } | null>(null)
  const [packaging, setPackaging] = useState(false)
  const [importVisible, setImportVisible] = useState(false)
  const [releaseVisible, setReleaseVisible] = useState(false)
  const [importedId, setImportedId] = useState<string | null>(null)
  const [annotationZip, setAnnotationZip] = useState<File | null>(null)
  const [annotationUploadProgress, setAnnotationUploadProgress] = useState(0)
  const [uploadingAnnotations, setUploadingAnnotations] = useState(false)

  const [importForm] = Form.useForm()
  const [releaseForm] = Form.useForm()

  const loadBatchesList = async () => {
    try {
      const res = await api.listBatches()
      setBatches(res)
      if (res.length > 0 && (!selectedBatchId || !res.some((batch) => batch.id === selectedBatchId))) {
        setSelectedBatchId(res[0].id)
      }
    } catch (e) {
      message.error('加载抽帧批次失败')
    }
  }

  const loadFramePage = async (batchId: string, nextPage: number, nextPageSize: number, nextFilter: ReviewStatusFilter, nextSearch: string) => {
    setLoading(true)
    try {
      const result = await api.listBatchFrames(batchId, nextPage, nextPageSize, nextFilter === 'all' ? undefined : nextFilter, nextSearch)
      setFrames(result.items); setPage(result.page); setPageSize(result.page_size); setPageTotal(result.total); setStatusCounts(result.status_counts)
    } catch (e) {
      message.error('加载批次详情失败')
    } finally {
      setLoading(false)
    }
  }

  const refreshRejectedSummary = async (batchId: string) => {
    try {
      setRejectedSummary(await api.getRejectedFramesSummary(batchId))
    } catch {
      setRejectedSummary({ count: 0, total_bytes: 0, skipped_annotated_count: 0, skipped_annotated_bytes: 0 })
    }
  }

  const loadBatchDetails = async (batchId: string, resetContext = false) => {
    setPendingSelections({}); setSelectedFrameNames([]); setSelectionAnchor(null); setAllMatching(false); setExcludedFrameIds([])
    if (resetContext) { setStatusFilter('all'); setSearch(''); setSearchInput('') }
    const nextPage = resetContext ? 1 : page
    const nextFilter = resetContext ? 'all' : statusFilter
    const nextSearch = resetContext ? '' : search
    void loadDuplicates(batchId)
    void refreshRejectedSummary(batchId)
    await loadFramePage(batchId, nextPage, pageSize, nextFilter, nextSearch)
  }

  useEffect(() => {
    void loadBatchesList()
    void api.getRecycleBinSummary().then(setRecycleSummary).catch(() => message.warning('回收站统计加载失败，请稍后刷新'))
  }, [])

  useEffect(() => {
    if (selectedBatchId) {
      const shouldRestore = restoreInitialContext.current
      restoreInitialContext.current = false
      void loadBatchDetails(selectedBatchId, !shouldRestore)
    }
    return () => { duplicateRequest.current++ }
  }, [selectedBatchId])

  useEffect(() => {
    const url = `${pathForView('review')}${reviewUrlSearch({ batch: selectedBatchId, status: statusFilter, page, search })}`
    window.history.replaceState({ ...window.history.state, view: 'review' }, '', url)
  }, [selectedBatchId, statusFilter, page, search])

  // Stats calculation
  const stats = useMemo(() => {
    const counts = { ...statusCounts }

    frames.forEach((f) => {
      const status = pendingSelections[f.filename]
      if (!status) return
      const before = f.status.startsWith('rejected') ? 'rejected' : f.status as 'candidate' | 'selected' | 'duplicate'
      const after = status.startsWith('rejected') ? 'rejected' : status as 'candidate' | 'selected' | 'duplicate'
      if (before !== after) { counts[before]--; counts[after]++ }
    })

    return { total: Object.values(counts).reduce((sum, value) => sum + value, 0), ...counts }
  }, [frames, pendingSelections, statusCounts])

  const visibleFrameNames = useMemo(() => frames.map((frame) => frame.filename), [frames])
  const visibleFrames = frames

  // Selection actions
  const changeStatus = (filename: string, status: string) => {
    if (saveLock.isSaving()) return
    setPendingSelections((prev) => ({
      ...prev,
      [filename]: status,
    }))
  }

  const toggleFrameSelection = (filename: string, shiftKey: boolean) => {
    if (saveLock.isSaving()) return
    const frame = frames.find((item) => item.filename === filename)
    if (allMatching && frame) {
      setExcludedFrameIds((current) => current.includes(frame.id) ? current.filter((id) => id !== frame.id) : [...current, frame.id])
      return
    }
    if (shiftKey && selectionAnchor) {
      setSelectedFrameNames((current) => selectFrameRange(visibleFrameNames, current, filename, selectionAnchor))
    } else {
      setSelectedFrameNames((current) => current.includes(filename) ? current.filter((name) => name !== filename) : [...current, filename])
    }
    setSelectionAnchor(filename)
  }

  const bulkStatusOptions = [
    { label: '保留', value: 'selected' },
    { label: '待筛选', value: 'candidate' },
    { label: '不要：模糊', value: 'rejected/blur' },
    { label: '不要：没有目标', value: 'rejected/no-target' },
    { label: '不要：重复', value: 'rejected/duplicate' },
    { label: '不要：隐私', value: 'rejected/privacy' },
    { label: '不要：其他', value: 'rejected/other' },
  ]
  // 历史数据里可能存在没有细分原因的 'rejected'，给一个可显示的选项，避免下拉框直接露出英文原值。
  const frameStatusOptions = [...bulkStatusOptions, { label: '已排除', value: 'rejected' }]

  const applySelectedStatus = (status: string) => {
    if (saveLock.isSaving()) return
    if (allMatching && selectedBatchId) {
      Modal.confirm({ title: `批量修改 ${Math.max(0, pageTotal - excludedFrameIds.length)} 张图片？`, content: '该操作将作为后台任务立即同步文件和数据库。', okText: '确认执行', onOk: async () => {
        const result = await api.bulkFrameSelection(selectedBatchId, { selection: { mode: 'all_matching', status: statusFilter === 'all' ? undefined : statusFilter, search, excluded_ids: excludedFrameIds }, target_status: status })
        props.onJobStarted(result.job_id)
        await waitForJob(result.job_id)
        setAllMatching(false); setExcludedFrameIds([]); await loadFramePage(selectedBatchId, 1, pageSize, statusFilter, search); message.success(`已更新 ${result.affected_count} 张图片`)
      } })
      return
    }
    setPendingSelections((current) => applyBulkStatus(current, selectedFrameNames, status))
    message.success(`已在本地修改 ${selectedFrameNames.length} 张图片，保存后同步 DB`)
  }

  const handleQuickMarkDuplicates = () => {
    if (saveLock.isSaving()) return
    const duplicateNames = [...new Set(duplicates.flatMap((group) => group.duplicates.map((path) => path.split('/').pop() ?? '').filter(Boolean)))]
    Modal.confirm({
      title: `标记 ${duplicateNames.length} 张重复图片？`,
      content: '这些修改会先保存在本地，点击“保存本地筛选并同步 DB”后才会写入数据库。',
      okText: '确认标记',
      cancelText: '取消',
      onOk: () => {
        if (saveLock.isSaving()) return
        setPendingSelections((current) => ({ ...current, ...Object.fromEntries(duplicateNames.map((name) => [name, 'rejected/duplicate'])) }))
        message.success(`已在本地标记 ${duplicateNames.length} 张重复图片`)
      },
    })
  }

  const loadPrelabelStats = async (modelSource: string, taskId: string) => {
    try {
      setPrelabelStats(await api.getPrelabelStats(modelSource, taskId))
    } catch {
      setPrelabelStats(undefined)
    }
  }

  const openPrelabel = async () => {
    if (!selectedBatchId) return
    const taskId = resolveReviewTaskId(selectedBatchId, batches, props.collections)
    if (!taskId) return message.error('无法确认当前批次的业务任务，请刷新批次列表后重试。')
    setPrelabelTaskId(taskId)
    setPrelabelOpen(true)
    setPrelabelLoading(true)
    setPrelabelStats(undefined)
    try {
      const models = await api.listLabelModels(taskId)
      setPrelabelModels(models)
      if (!models.length) {
        setPrelabelModel(undefined)
        message.warning('该任务还没有可用的已发布模型，请先在模型页发布同类型模型。')
        return
      }
      const first = models[0].model_source
      setPrelabelModel(first)
      void loadPrelabelStats(first, taskId)
    } catch (error) {
      message.error(error instanceof Error ? error.message : '读取可用模型失败')
    } finally {
      setPrelabelLoading(false)
    }
  }

  const startPrelabel = async () => {
    if (!selectedBatchId || !prelabelModel || !prelabelTaskId) return
    setPrelabelLoading(true)
    try {
      await api.syncAnnotationImages(prelabelTaskId)
      const result = await api.startBatchPrelabel(selectedBatchId, {
        model_source: prelabelModel,
        confidence: prelabelConfidence,
        iou: prelabelIou,
        overwrite: prelabelOverwrite,
      })
      setPrelabelOpen(false)
      props.onJobStarted(result.job_id, result.run_id)
      message.success(`已开始预标注 ${result.frames_total} 张图片${result.frames_skipped ? `，跳过 ${result.frames_skipped} 张已有标注` : ''}`)
    } catch (error) {
      message.error(error instanceof Error ? error.message : '启动预标注失败')
    } finally {
      setPrelabelLoading(false)
    }
  }

  const saveSelections = (refresh = true): Promise<void> => {
    if (!selectedBatchId) return Promise.resolve()
    const selections = { ...pendingSelections }
    return saveLock.run(async () => {
      setSubmitting(true)
      try {
        await api.updateFrameSelection(selectedBatchId, selections)
        if (!mounted.current) return
        message.success('同步筛选状态成功！')
        if (refresh) await loadBatchDetails(selectedBatchId)
        else setPendingSelections({})
      } catch (e) {
        if (mounted.current) message.error(e instanceof Error ? e.message : '保存筛选失败')
        throw e
      } finally {
        if (mounted.current) setSubmitting(false)
      }
    })
  }

  const saveAndEnterAnnotation = async () => {
    if (saveLock.isSaving()) return
    const annotationTaskId = resolveReviewTaskId(selectedBatchId, batches, props.collections)
    if (!annotationTaskId) return message.error('无法确认当前批次的业务任务，请刷新批次列表后重试。')
    try {
      await saveAndHandoff(
        async () => { if (Object.keys(pendingSelections).length > 0) await saveSelections(false) },
        () => {
          if (!mounted.current) return
          props.onNavigationGuardChange(null)
          props.onNavigate('annotation', { search: annotationHandoffSearch(annotationTaskId) })
        },
      )
    } catch {
      if (mounted.current) message.warning('筛选尚未保存，未进入标注；请重试保存。')
    }
  }

  const requestBatchChange = (nextBatchId: string) => {
    if (saveLock.isSaving()) return
    const pendingCount = Object.keys(pendingSelections).length
    if (pendingCount === 0) {
      setSelectedBatchId(nextBatchId)
      return
    }
    let dialog: ReturnType<typeof Modal.confirm>
    dialog = Modal.confirm({
      title: '切换批次前保存修改？',
      content: <div><p>当前批次有 {pendingCount} 项图片状态尚未同步到数据库。</p><Button danger type="link" onClick={() => { setPendingSelections({}); dialog.destroy(); setSelectedBatchId(nextBatchId) }}>放弃修改并切换</Button></div>,
      okText: '保存并切换',
      cancelText: '继续编辑',
      onOk: async () => { await saveSelections(); setSelectedBatchId(nextBatchId) },
    })
  }

  useEffect(() => {
    props.onNavigationGuardChange({
      pendingCount: Object.keys(pendingSelections).length,
      busy: submitting,
      save: saveSelections,
      discard: () => setPendingSelections({}),
    })
    return () => props.onNavigationGuardChange(null)
  }, [pendingSelections, submitting])

  const refreshRecycleSummary = async () => {
    setRecycleSummary(await api.getRecycleBinSummary())
  }

  const loadRecycle = async (nextPage = 1) => {
    setRecycleLoading(true)
    try {
      const [result, summary] = await Promise.all([api.listRecycledFrames(nextPage, 20), api.getRecycleBinSummary()])
      setRecycleItems(result.items)
      setRecyclePage(result.page)
      setRecycleTotal(result.total)
      setRecycleSummary(summary)
    } catch (error) {
      message.error(error instanceof Error ? error.message : '加载回收站失败')
    } finally {
      setRecycleLoading(false)
    }
  }

  const appendImages = async () => {
    if (!selectedBatchId || appendFiles.length === 0) return
    const filesToUpload = appendFiles
    let completedFiles = 0
    setAppendUploading(true)
    setAppendProgress(0)
    setAppendPhase('uploading')
    setAppendError('')
    try {
      const result = await api.appendBatchImages(selectedBatchId, filesToUpload, (completed) => {
        completedFiles = completed
        setAppendFiles(filesToUpload.slice(completed))
      }, (percent, phase) => { setAppendProgress(percent); setAppendPhase(phase) })
      if (result.imported_count === 0) {
        setAppendFiles(filesToUpload)
        setAppendError('图片校验失败，请查看失败详情后重试')
        showImageImportFailures(result.failures, 0)
        return
      }
      setAppendVisible(false)
      setAppendFiles([])
      setAppendProgress(0)
      setStatusFilter('candidate')
      setPage(1)
      setSearch('')
      setSearchInput('')
      void loadDuplicates(selectedBatchId)
      void refreshRejectedSummary(selectedBatchId)
      if (result.failures.length) showImageImportFailures(result.failures, result.imported_count)
      await loadFramePage(selectedBatchId, 1, pageSize, 'candidate', '')
      props.refreshDashboard()
      message.success(`已追加 ${result.imported_count} 张图片，已切换到待筛选`)
    } catch (error) {
      const detail = error instanceof Error ? error.message : '追加图片失败'
      setAppendError(completedFiles > 0 ? `已处理 ${completedFiles} 张，剩余 ${filesToUpload.length - completedFiles} 张仍可重试：${detail}` : detail)
      message.error(completedFiles > 0
        ? `已处理 ${completedFiles} 张，剩余 ${filesToUpload.length - completedFiles} 张仍保留在列表中：${detail}`
        : detail)
      if (error instanceof ImageImportBatchError) {
        if (error.failures.length) showImageImportFailures(error.failures, error.importedCount)
        if (error.importedCount) {
          void loadFramePage(selectedBatchId, 1, pageSize, 'candidate', '')
          props.refreshDashboard()
        }
      }
    } finally {
      setAppendUploading(false)
    }
  }

  const appendVideos = async () => {
    if (!selectedBatchId || appendVideoFiles.length === 0) return
    if (appendVideoEndSeconds != null && appendVideoEndSeconds <= (appendVideoStartSeconds ?? 0)) {
      message.error('结束时间必须大于开始时间')
      return
    }
    setAppendVideoUploading(true)
    setAppendVideoProgress(0)
    setAppendVideoPhase('uploading')
    setAppendVideoError('')
    try {
      const result = await api.appendBatchVideos(
        selectedBatchId,
        appendVideoFiles,
        {
          interval: appendVideoInterval,
          quality: appendVideoQuality,
          startSeconds: appendVideoStartSeconds,
          endSeconds: appendVideoEndSeconds,
          maxFrames: appendVideoMaxFrames,
        },
        setAppendVideoProgress,
        setAppendVideoPhase,
      )
      setAppendVideoVisible(false)
      setAppendVideoFiles([])
      props.onJobStarted(result.job_id)
      message.success(`已上传 ${result.uploaded_count} 个视频，正在后台抽帧`)
    } catch (error) {
      const detail = error instanceof Error ? error.message : '追加视频失败'
      setAppendVideoError(detail)
      message.error(detail)
    } finally {
      setAppendVideoUploading(false)
    }
  }

  const trashSelected = () => {
    if (!selectedBatchId) return
    // Selections survive page changes, so resolve them by filename on the server
    // instead of keeping only the rows that happen to be on the current page.
    const explicitNames = [...selectedFrameNames]
    const count = allMatching ? Math.max(0, pageTotal - excludedFrameIds.length) : explicitNames.length
    if (count === 0) return message.warning('请先选择要移入回收站的图片')
    Modal.confirm({
      title: `移入回收站（${count} 张）`,
      content: recycleTrashConfirmation(count),
      okText: '移入回收站',
      okButtonProps: { danger: true },
      onOk: async () => {
        const result = await api.trashBatchFrames(selectedBatchId, allMatching
          ? { mode: 'all_matching', status: statusFilter === 'all' ? undefined : statusFilter, search, excluded_ids: excludedFrameIds, request_id: createRequestId() }
          : { mode: 'explicit', ids: [], names: explicitNames, request_id: createRequestId() })
        setAllMatching(false); setExcludedFrameIds([]); setSelectedFrameNames([]); setSelectionAnchor(null)
        await Promise.all([loadFramePage(selectedBatchId, 1, pageSize, statusFilter, search), refreshRecycleSummary()])
        props.refreshDashboard()
        message.success(`已将 ${result.affected_count} 张图片移入回收站`)
      },
    })
  }

  const purgeRejected = () => {
    if (!selectedBatchId) return
    const pending = Object.keys(pendingSelections).length
    if (pending > 0) return message.warning('请先保存当前修改，再永久删除已排除图片')
    if (rejectedSummary.count === 0) {
      return message.info(rejectedSummary.skipped_annotated_count > 0
        ? `还有 ${rejectedSummary.skipped_annotated_count} 张带标注的已排除图片已保留，不会被删除`
        : '当前批次没有可删除的已排除图片')
    }
    const batchId = selectedBatchId
    const summary = rejectedSummary
    Modal.confirm({
      title: `永久删除已排除图片（${summary.count} 张）？`,
      content: rejectedPurgeConfirmation(summary.count, summary.total_bytes, summary.skipped_annotated_count),
      okText: '永久删除',
      okButtonProps: { danger: true },
      onOk: async () => {
        setPurgingRejected(true)
        try {
          const result = await api.purgeRejectedFrames(batchId, summary.count)
          setSelectedFrameNames([]); setAllMatching(false); setExcludedFrameIds([]); setSelectionAnchor(null)
          await Promise.all([loadBatchDetails(batchId), refreshRecycleSummary()])
          props.refreshDashboard()
          const skipped = result.skipped_annotated_count > 0 ? `；已保留 ${result.skipped_annotated_count} 张带标注图片` : ''
          if (result.failed_keys.length > 0) {
            message.warning(`已删除 ${result.deleted_count} 张，释放 ${formatRecycleBytes(result.released_bytes)}；${result.failed_keys.length} 个文件未能从磁盘移除${skipped}`)
          } else {
            message.success(`已永久删除 ${result.deleted_count} 张已排除图片，释放 ${formatRecycleBytes(result.released_bytes)}${skipped}`)
          }
        } catch (error) {
          message.error(error instanceof Error ? error.message : '永久删除已排除图片失败')
          void refreshRejectedSummary(batchId)
          throw error
        } finally {
          setPurgingRejected(false)
        }
      },
    })
  }

  const restoreFrame = async (id: string) => {
    try {
      await api.restoreRecycledFrames([id])
      await Promise.all([loadRecycle(recyclePage), selectedBatchId ? loadFramePage(selectedBatchId, page, pageSize, statusFilter, search) : Promise.resolve()])
      props.refreshDashboard()
      message.success('图片及原标注已恢复')
    } catch (error) { message.error(error instanceof Error ? error.message : '恢复失败') }
  }

  const purgeFrame = (id: string) => Modal.confirm({
    title: '永久删除图片？', content: recyclePurgeConfirmation(1), okText: '永久删除', okButtonProps: { danger: true },
    onOk: async () => {
      await api.purgeRecycledFrames([id])
      const nextPage = recycleItems.length === 1 && recyclePage > 1 ? recyclePage - 1 : recyclePage
      await loadRecycle(nextPage)
      props.refreshDashboard()
      message.success('图片和原标注已永久删除')
    },
  })

  const purgeExpired = () => Modal.confirm({
    title: '清理已过期内容？', content: '仅永久删除已超过 7 天保留期的图片及原标注，删除后无法恢复。', okText: '清理过期内容', okButtonProps: { danger: true },
    onOk: async () => {
      const result = await api.purgeExpiredRecycledFrames()
      await loadRecycle(1)
      props.refreshDashboard()
      message.success(`已清理 ${result.deleted_count} 张过期图片，释放 ${formatRecycleBytes(result.released_bytes)}`)
    },
  })

  // Annotation Package Export
  const handleExportPackage = async () => {
    if (!selectedBatchId) return
    setPackaging(true)
    try {
      const res = await api.createAnnotationPackage(selectedBatchId)
      setPackageResult(res)
      message.success('标注包打包成功！')
    } catch (e) {
      message.error(e instanceof Error ? e.message : '打包失败')
    } finally {
      setPackaging(false)
    }
  }

  // Annotation Import & Release
  const handleImportSubmit = async (values: any) => {
    if (!annotationZip) return message.warning('请选择 Roboflow 导出的 ZIP 文件')
    try {
      setUploadingAnnotations(true)
      setAnnotationUploadProgress(0)
      const res = await api.uploadAnnotations(
        values.task_id,
        annotationZip,
        values.project,
        values.provider_version,
        setAnnotationUploadProgress,
      )
      setImportedId(res.import_id)
      setImportVisible(false)
      setAnnotationZip(null)
      importForm.resetFields()
      message.success(`安全导入成功！包含 ${res.sample_count} 个样本`)
      props.refreshDashboard()
    } catch (e) {
      Modal.error({
        title: '标注回导校验失败',
        content: e instanceof Error ? e.message : '未知错误',
      })
    } finally {
      setUploadingAnnotations(false)
      setAnnotationUploadProgress(0)
    }
  }

  const handleReleaseSubmit = async (values: any) => {
    try {
      const res = await api.releaseDataset(
        values.task_id,
        values.annotation_import_id,
        values.display_name,
        values.version
      )
      setReleaseVisible(false)
      releaseForm.resetFields()
      setImportedId(null)
      message.success(`数据集版本 v${values.version} 发布成功！已挂载 DVC`)
      props.refreshDashboard()
    } catch (e) {
      message.error(e instanceof Error ? e.message : '数据集发布失败')
    }
  }

  const batchLabel = (batch: { id: string; collection_id: string }) => {
    const collection = props.collections.find((item) => item.id === batch.collection_id)
    const task = collection ? props.tasks.find((item) => item.id === collection.task_id) : undefined
    const name = task ? taskDisplayName(task) : collection?.task_id ?? batch.collection_id
    const when = collection ? formatBeijingDateTime(collection.created_at, 'MM-DD HH:mm') : ''
    return when ? `${name} · ${when}` : name
  }
  const selectedBatch = batches.find((batch) => batch.id === selectedBatchId)
  const selectedCollection = selectedBatch
    ? props.collections.find((collection) => collection.id === selectedBatch.collection_id)
    : undefined
  const selectedTask = selectedCollection ? props.tasks.find((task) => task.id === selectedCollection.task_id) : undefined
  const pendingCount = Object.keys(pendingSelections).length
  const decidedCount = stats.selected + stats.rejected
  const decidedPercent = stats.total ? Math.round((decidedCount / stats.total) * 100) : 0

  return (
    <div className="stack interactive-panel review-page" inert={submitting} aria-busy={submitting}>
      <Card className="step-card review-intro">
        <div className="review-intro-text">
          <h2>筛选图片</h2>
          <p>从这批抽出来的图片里留下能用的，把模糊、重复、没有目标的排除掉。这里留下多少，下一步就标注多少。</p>
        </div>
        <div className="review-batch-picker">
          <span>当前图片批次</span>
          <Select
            style={{ width: 300 }}
            disabled={submitting}
            value={selectedBatchId ?? undefined}
            onChange={requestBatchChange}
            options={batches.map((b) => ({ label: batchLabel(b), value: b.id }))}
            optionRender={(option) => <span title={String(option.value)}>{option.label}</span>}
            placeholder="还没有可筛选的图片"
          />
          <Tooltip title="刷新批次列表"><Button icon={<RefreshCw size={14} />} onClick={loadBatchesList} /></Tooltip>
        </div>
      </Card>

      {!selectedBatchId ? (
        <Card className="step-card">
          <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="这里还没有可以筛选的图片">
            <p className="review-empty-hint">先去「数据导入」上传视频或图片，生成图片之后回到这里逐张挑选。</p>
            <Button type="primary" onClick={() => props.onNavigate('videos')}>去数据导入</Button>
          </Empty>
        </Card>
      ) : null}

      {selectedBatchId && (
        <Card className="review-batch-workspace">
          <div className="review-batch-summary">
            <div className="review-batch-identity">
              <span>这一批</span>
              <h3 title={selectedBatchId ?? ''}>{selectedTask ? taskDisplayName(selectedTask) : selectedCollection?.task_id ?? selectedBatchId}</h3>
              <small className="review-batch-note">
                {selectedCollection ? `${formatBeijingDateTime(selectedCollection.created_at, 'YYYY-MM-DD HH:mm')} 抽的图 · ` : ''}
                <code>{selectedBatchId}</code>
              </small>
            </div>
            <div className="review-batch-metrics" aria-label="这批图片的去留统计">
              <div><span>总数</span><strong>{stats.total}</strong></div>
              <div className="selected"><span>已保留</span><strong>{stats.selected}</strong></div>
              <div className="rejected"><span>已排除</span><strong>{stats.rejected}</strong></div>
              <div><span>还没决定</span><strong>{stats.candidate}</strong></div>
            </div>
          </div>
          <div className="review-decided">
            <Progress percent={decidedPercent} showInfo={false} size="small" strokeColor="#2f7a5a" trailColor="#e8eeeb" />
            <span>{stats.candidate > 0 ? `还剩 ${stats.candidate} 张没决定` : '这一批都决定完了'}</span>
          </div>
          <div className="review-batch-actions">
            <div className="review-primary-actions">
              <Button type="primary" icon={<PencilRuler size={15} />} loading={submitting} disabled={(stats.selected === 0 && !Object.values(pendingSelections).includes('selected')) || submitting || appendUploading || appendVideoUploading} onClick={() => void saveAndEnterAnnotation()}>保存并去标注</Button>
              <Button onClick={() => void saveSelections().catch(() => undefined)} loading={submitting} disabled={pendingCount === 0}>
                {pendingCount ? `保存修改（${pendingCount}）` : '修改已保存'}
              </Button>
              <Dropdown menu={{ items: [
                { key: 'images', label: '追加图片', onClick: () => { setAppendFiles([]); setAppendProgress(0); setAppendError(''); setAppendVisible(true) } },
                { key: 'video', label: '追加视频（抽成图片）', onClick: () => { setAppendVideoFiles([]); setAppendVideoProgress(0); setAppendVideoError(''); setAppendVideoVisible(true) } },
              ] }}>
                <Button icon={<Upload size={15} />}>追加素材</Button>
              </Dropdown>
              <Button icon={<ScanSearch size={15} />} loading={prelabelLoading} disabled={submitting || appendUploading || appendVideoUploading} onClick={() => void openPrelabel()}>用模型预标注</Button>
            </div>
            <div className="review-batch-danger-actions">
              <Button icon={<FolderArchive size={15} />} onClick={() => { setRecycleOpen(true); void loadRecycle(1) }}>回收站（{recycleSummary.item_count}）</Button>
              <Button danger icon={<Trash2 size={15} />} disabled={!allMatching && selectedFrameNames.length === 0} onClick={trashSelected}>移入回收站</Button>
              <Button danger icon={<X size={15} />} loading={purgingRejected} disabled={!selectedBatchId || rejectedSummary.count === 0 || pendingCount > 0 || submitting} title={pendingCount > 0 ? '请先保存当前修改' : rejectedPurgeTooltip(rejectedSummary.count, rejectedSummary.skipped_annotated_count)} onClick={purgeRejected}>永久删除已排除（{rejectedSummary.count}）</Button>
              <Dropdown menu={{ items: [
                { key: 'delete-record', danger: true, label: '删除批次记录（保留文件）', onClick: () => selectedBatchId && Modal.confirm({ title:'删除这个批次？', content:'批次里的筛选记录和标注记录会一起删除，抽出来的图片文件保留。', okButtonProps:{danger:true}, onOk:async()=>{try{await api.deleteFrameBatch(selectedBatchId,false);setSelectedBatchId(null);setFrames([]);await loadBatchesList();props.refreshDashboard();message.success('批次已删除')}catch(error){message.error(error instanceof Error?error.message:'删除批次失败');throw error}} }) },
                { key: 'delete-artifacts', danger: true, label: '批次和图片一起删除', onClick: () => selectedBatchId && Modal.confirm({ title:'连图片文件一起删除？', content:'抽出来的图片、筛选记录和标注记录都会被永久删除，不能恢复。', okButtonProps:{danger:true}, onOk:async()=>{try{await api.deleteFrameBatch(selectedBatchId,true);setSelectedBatchId(null);setFrames([]);await loadBatchesList();props.refreshDashboard();message.success('批次和图片已删除')}catch(error){message.error(error instanceof Error?error.message:'删除批次失败');throw error}} }) },
              ] }}>
                <Button danger icon={<MoreHorizontal size={16} />}>批次</Button>
              </Dropdown>
            </div>
          </div>
          <p className={`review-save-hint ${pendingCount ? 'pending' : ''}`}>
            {pendingCount
              ? `有 ${pendingCount} 处修改还没写入数据库，离开这一页之前记得点「保存修改」。`
              : '所有修改都已保存。'}
          </p>

          <Tabs defaultActiveKey="frames" items={[
            {
              key: 'duplicates',
              label: duplicatesLoading ? '重复图片（检查中…）' : duplicatesError ? '重复图片（检查失败）' : `重复图片（${duplicates.length} 组）`,
              children: (
                <div>
                  <Alert
                    type="info"
                    showIcon
                    message="下面这些图几乎是同一个画面"
                    description="系统按图像指纹找出的重复帧。每组留一张主帧，其余标成重复，免得同一个画面在训练集里反复出现。"
                    action={<Button size="small" type="primary" disabled={duplicatesLoading || duplicatesError || duplicates.length === 0} onClick={handleQuickMarkDuplicates}>把副本都标成重复</Button>}
                    style={{ marginBottom: 16 }}
                  />
                  {duplicateDisplayState(duplicatesLoading, duplicatesError, duplicates.length) === 'loading' ? (
                    <div className="duplicate-loading"><Spin /> 正在检查重复图片…</div>
                  ) : duplicateDisplayState(duplicatesLoading, duplicatesError, duplicates.length) === 'error' ? (
                    <Alert type="error" message="重复图片检查失败" action={<Button onClick={() => selectedBatchId && void loadDuplicates(selectedBatchId)}>重试</Button>} />
                  ) : duplicateDisplayState(duplicatesLoading, duplicatesError, duplicates.length) === 'empty' ? (
                    <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="未发现近重复图片" />
                  ) : (
                    <div className="duplicate-groups">
                      {visibleDuplicateGroups(duplicates, duplicateLimit).map((group, idx) => (
                        <div className="duplicate-group" key={idx}>
                          <div className="duplicate-group-header">
                            <span>第 {idx + 1} 组</span>
                            <Tag color="warning">另有 {group.duplicates.length} 张几乎一样</Tag>
                          </div>
                          <div className="duplicate-group-grid">
                            <div className="duplicate-card">
                              <Card hoverable cover={<img alt="main" className="image-card-img" loading="lazy" decoding="async" src={group.canonical_frame_id ? api.getFrameThumbnailUrl(group.canonical_frame_id) : api.getFrameAssetUrl(group.canonical)} />}>
                                <Card.Meta title="主帧 (保留)" description={group.canonical.split('/').pop()} />
                              </Card>
                            </div>
                            <div style={{ display: 'flex', alignItems: 'center', color: '#c5c5c5' }}>
                              <ArrowRight size={24} />
                            </div>
                            {group.duplicates.map((dupPath, dupIdx) => {
                              const dupFilename = dupPath.split('/').pop() ?? ''
                              const currentStatus = pendingSelections[dupFilename] ?? 'candidate'
                              return (
                                <div className="duplicate-card" key={dupIdx}>
                                  <Card
                                    hoverable
                                    cover={<img alt="dup" className="image-card-img" loading="lazy" decoding="async" src={group.duplicate_frame_ids?.[dupIdx] ? api.getFrameThumbnailUrl(group.duplicate_frame_ids[dupIdx]) : api.getFrameAssetUrl(dupPath)} />}
                                    actions={[
                                      currentStatus === 'rejected/duplicate' ? (
                                        <Button size="small" type="dashed" danger onClick={() => changeStatus(dupFilename, 'candidate')}>
                                          取消标记
                                        </Button>
                                      ) : (
                                        <Button size="small" danger onClick={() => changeStatus(dupFilename, 'rejected/duplicate')}>
                                          标为重复
                                        </Button>
                                      )
                                    ]}
                                    style={{
                                      borderColor: currentStatus === 'rejected/duplicate' ? '#986018' : undefined,
                                      borderWidth: currentStatus === 'rejected/duplicate' ? 2 : 1,
                                    }}
                                  >
                                    <Card.Meta title="重复帧" description={dupFilename} />
                                    {currentStatus === 'rejected/duplicate' && (
                                      <div className="image-badge duplicate">重复帧</div>
                                    )}
                                  </Card>
                                </div>
                              )
                            })}
                          </div>
                        </div>
                      ))}
                      {duplicateLimit < duplicates.length && <Button onClick={() => setDuplicateLimit((limit) => limit + DUPLICATE_PAGE_SIZE)}>加载更多</Button>}
                    </div>
                  )}
                </div>
              )
            },
            {
              key: 'frames',
              label: `逐张挑选（${frames.length}）`,
              children: (
                <div>
                  {loading ? (
                    <Skeleton active />
                  ) : (
                    <>
                      <div className="bulk-review-toolbar">
                        <div className="bulk-review-group">
                          <Select<ReviewStatusFilter> disabled={submitting} value={statusFilter} onChange={(value) => { setStatusFilter(value); setAllMatching(false); setExcludedFrameIds([]); if (selectedBatchId) void loadFramePage(selectedBatchId, 1, pageSize, value, search) }} options={[
                            { label: `全部（${stats.total}）`, value: 'all' },
                            { label: `还没决定（${stats.candidate}）`, value: 'candidate' },
                            { label: `已保留（${stats.selected}）`, value: 'selected' },
                            { label: `已排除（${stats.rejected}）`, value: 'rejected' },
                          ]} />
                          <Button onClick={() => setSelectedFrameNames((current) => [...new Set([...current, ...visibleFrameNames])])}>选中本页（{visibleFrameNames.length}）</Button>
                          <Button disabled={pageTotal === 0} onClick={() => { setAllMatching(true); setSelectedFrameNames([]); setExcludedFrameIds([]) }}>选中全部 {pageTotal} 张</Button>
                          <Button disabled={!allMatching && selectedFrameNames.length === 0} onClick={() => { setAllMatching(false); setExcludedFrameIds([]); setSelectedFrameNames([]); setSelectionAnchor(null) }}>取消选择</Button>
                        </div>
                        <div className="bulk-review-group">
                          <Input.Search value={searchInput} placeholder="按文件名搜索" onChange={(event) => setSearchInput(event.target.value)} onSearch={(value) => { setSearch(value); setAllMatching(false); if (selectedBatchId) void loadFramePage(selectedBatchId, 1, pageSize, statusFilter, value) }} style={{ width: 190 }} />
                          <span>{allMatching ? <>已选 <strong>{Math.max(0, pageTotal - excludedFrameIds.length)}</strong> 张</> : <>已选 <strong>{selectedFrameNames.length}</strong> 张</>} · 待保存 <strong>{pendingCount}</strong> 项</span>
                          <Select placeholder="批量修改选中图片" disabled={submitting || (!allMatching && selectedFrameNames.length === 0)} value={undefined} onChange={applySelectedStatus} options={bulkStatusOptions} />
                        </div>
                      </div>
                      <div className="image-grid">
                      {visibleFrames.map((frame) => {
                        const status = effectiveFrameStatus(frame, pendingSelections)
                        const imageSrc = api.getFrameAssetUrl(frame.stored_path)
                        const checked = allMatching ? !excludedFrameIds.includes(frame.id) : selectedFrameNames.includes(frame.filename)

                        return (
                          <div className={`image-card ${status.startsWith('rejected') ? 'rejected' : status === 'selected' ? 'selected' : ''} ${checked ? 'bulk-selected' : ''}`} key={frame.id} onClick={(event) => { if (!(event.target as HTMLElement).closest('.ant-select, .ant-select-dropdown')) toggleFrameSelection(frame.filename, event.shiftKey) }}>
                            <label className="image-select-checkbox" onClick={(event) => event.stopPropagation()}><input type="checkbox" checked={checked} readOnly onClick={(event) => toggleFrameSelection(frame.filename, event.shiftKey)} /><span>选择</span></label>
                            <ReviewFrameImage name={frame.filename} src={imageSrc} />

                            {/* Visual status badge */}
                            {status === 'selected' && <div className="image-badge selected">{reviewStatusLabel(status)}</div>}
                            {status.startsWith('rejected') && <div className="image-badge rejected">{reviewStatusLabel(status)}</div>}
                            {status === 'candidate' && <div className="image-badge candidate">{reviewStatusLabel(status)}</div>}

                            <div className="image-card-body">
                              <span className="image-card-title" title={frame.filename}>{frame.filename}</span>
                              <div className="image-card-meta">
                                <span>第 {frame.frame_index + 1} 张</span>
                                <span>{(frame.timestamp_ms / 1000).toFixed(1)} 秒</span>
                              </div>
                              <div className="image-card-actions">
                                <Select
                                  size="small"
                                  disabled={submitting}
                                  style={{ width: '100%' }}
                                  value={status}
                                  onChange={(val) => changeStatus(frame.filename, val)}
                                  options={frameStatusOptions}
                                />
                              </div>
                            </div>
                          </div>
                        )
                      })}
                    </div>
                    <div className="frame-pagination"><Pagination current={page} pageSize={pageSize} total={pageTotal} showSizeChanger pageSizeOptions={[30, 60, 120]} showTotal={(total) => `共 ${total} 张`} onChange={(nextPage, nextSize) => { if (selectedBatchId) void loadFramePage(selectedBatchId, nextPage, nextSize, statusFilter, search) }} /></div>
                    </>
                  )}
                </div>
              )
            },
            {
              key: 'packaging',
              label: '标注与导出',
              children: (
                <Row gutter={[20, 20]}>
                  <Col span={12}>
                    <Card title="第 1 步：导出标注包" style={{ height: '100%' }}>
                      <p>把这一批里“已保留”的图片和清单打成一个 ZIP，可以拿去 Roboflow 这类工具里标注。</p>
                      <Button type="primary" icon={<Download size={14} />} onClick={handleExportPackage} loading={packaging}>
                        导出 ZIP 标注包
                      </Button>

                      {packageResult && (
                        <div style={{ marginTop: 16, padding: 12, background: '#f8fafc', border: '1px solid #e2e8f0', borderRadius: 4 }}>
                          <div><strong>SHA-256:</strong> <code style={{ fontSize: 11 }}>{packageResult.sha256}</code></div>
                          <div style={{ marginTop: 8 }}>
                            <Button type="dashed" size="small" href={api.getAnnotationPackageUrl(selectedBatchId)}>
                              下载标注 ZIP ({selectedBatchId}.zip)
                            </Button>
                          </div>
                        </div>
                      )}
                    </Card>
                  </Col>

                  <Col span={12}>
                    <Card title="第 2 步：回导标注结果" style={{ height: '100%' }}>
                      <p>标注完成后，把工具导出的 YOLO 检测/分割压缩包传回来，系统会校验格式再入库。</p>
                      <Space direction="vertical" style={{ width: '100%' }}>
                        <Button type="primary" icon={<Upload size={14} />} onClick={() => {
                          importForm.setFieldsValue({
                            task_id: props.tasks[0]?.id,
                            project: props.tasks[0]?.id,
                            provider_version: '1'
                          })
                          setImportVisible(true)
                        }}>
                          导入标注 ZIP 包
                        </Button>

                        {importedId && (
                          <div style={{ marginTop: 16, padding: 12, background: '#f0fdf4', border: '1px solid #bbf7d0', borderRadius: 4 }}>
                            <Alert type="success" showIcon message="标注已安全载入" description={`Import ID: ${importedId}`} style={{ marginBottom: 12 }} />
                            <Button type="primary" onClick={() => {
                              releaseForm.setFieldsValue({
                                task_id: props.tasks[0]?.id,
                                annotation_import_id: importedId,
                                display_name: `${props.tasks[0]?.id ?? ''} 数据集`,
                                version: '1.0.0'
                              })
                              setReleaseVisible(true)
                            }}>
                              发布不可变数据集
                            </Button>
                          </div>
                        )}
                      </Space>
                    </Card>
                  </Col>
                </Row>
              )
            }
          ]} />
        </Card>
      )}

      <Modal
        title="模型批量预标注"
        open={prelabelOpen}
        okText="开始预标注"
        cancelText="取消"
        confirmLoading={prelabelLoading}
        okButtonProps={{ disabled: !prelabelModel }}
        onOk={() => void startPrelabel()}
        onCancel={() => setPrelabelOpen(false)}
        width={620}
      >
        <Space direction="vertical" style={{ width: '100%' }}>
          <Alert
            type="info"
            showIcon
            message={`当前批次：${selectedBatchId ?? '-'} · 业务任务：${prelabelTaskId ?? '-'}`}
            description="模型会为批次中已保留、尚未标注的图片生成“待确认”草稿；草稿不进入导出数据集，需要在标注页确认或修改后才生效。已审核和已有标注的图片默认跳过。"
          />
          <label>检测模型</label>
          <Select
            value={prelabelModel}
            loading={prelabelLoading}
            placeholder="没有可用模型"
            onChange={(value) => {
              setPrelabelModel(value)
              if (prelabelTaskId) void loadPrelabelStats(value, prelabelTaskId)
            }}
            options={prelabelModels.map((model) => ({
              value: model.model_source,
              label: `${model.name} · 可映射 ${model.mapped_classes}/${model.classes.length} 类`,
            }))}
          />
          {(() => {
            const model = prelabelModels.find((item) => item.model_source === prelabelModel)
            return model && model.unmapped_classes.length
              ? <Alert type="warning" showIcon message={`以下模型类别无法映射到任务类别，对应目标会被忽略：${model.unmapped_classes.join('、')}`} />
              : null
          })()}
          <label>置信度阈值：{prelabelConfidence.toFixed(2)}</label>
          <Slider min={0.05} max={0.95} step={0.05} value={prelabelConfidence} onChange={setPrelabelConfidence} />
          <label>IoU 阈值：{prelabelIou.toFixed(2)}</label>
          <Slider min={0.3} max={0.9} step={0.05} value={prelabelIou} onChange={setPrelabelIou} />
          <Checkbox checked={prelabelOverwrite} onChange={(event) => setPrelabelOverwrite(event.target.checked)}>
            覆盖已有草稿（不会覆盖已确认标注和已审核图片）
          </Checkbox>
          {prelabelStats && <div className="prelabel-stats">
            <div><span>历史草稿</span><strong>{prelabelStats.totals.created}</strong></div>
            <div><span>待确认</span><strong>{prelabelStats.totals.draft}</strong></div>
            <div><span>已采纳</span><strong>{prelabelStats.totals.confirmed}</strong></div>
            <div><span>已拒绝</span><strong>{prelabelStats.totals.rejected}</strong></div>
            <div><span>采纳率</span><strong>{prelabelStats.adoption_rate == null ? '暂无' : `${Math.round(prelabelStats.adoption_rate * 100)}%`}</strong></div>
          </div>}
        </Space>
      </Modal>
      <Modal
        title={`向批次 ${selectedBatchId ?? ''} 追加图片`}
        open={appendVisible}
        confirmLoading={appendUploading}
        okText={appendUploading ? `正在分批上传 ${appendProgress}%` : '上传并追加'}
        okButtonProps={{ disabled: appendFiles.length === 0 }}
        closable={!appendUploading}
        onOk={() => void appendImages()}
        onCancel={() => { if (!appendUploading) { setAppendVisible(false); setAppendFiles([]); setAppendProgress(0) } }}
        maskClosable={!appendUploading}
      >
        <AntUpload.Dragger
          multiple
          accept=".jpg,.jpeg,.png,.bmp,.webp"
          showUploadList={false}
          fileList={[]}
          beforeUpload={(file, incomingFiles) => {
            if (file.uid === incomingFiles[0]?.uid) {
              const { accepted, failures } = partitionImageUploads(incomingFiles as File[])
              if (failures.length) showImageSelectionFailures(failures)
              const combined = [...appendFiles, ...accepted]
              const error = uploadLimitError(combined, 'image')
              if (error) message.error(error)
              else {
                setAppendFiles(combined)
                setAppendProgress(0)
              }
            }
            return AntUpload.LIST_IGNORE
          }}
          disabled={appendUploading}
        >
          <p className="ant-upload-drag-icon"><Images size={38} /></p><p>拖入图片或点击选择</p><p className="ant-upload-hint">{IMAGE_UPLOAD_GUIDANCE}</p>
        </AntUpload.Dragger>
        {appendFiles.length > 0 && (
          <Alert
            type="success"
            showIcon
            style={{ marginTop: 16 }}
            message={`已选择 ${appendFiles.length} 张图片，共 ${formatBytes(appendFiles.reduce((total, file) => total + file.size, 0))}`}
            description={appendUploading ? '正在按每批最多 50 张、256 MB 顺序上传，请勿关闭页面。' : (
              <Space>
                <span>上传时会自动拆分请求，避免大量图片导致页面或服务端内存溢出。</span>
                <Button size="small" onClick={() => { setAppendFiles([]); setAppendProgress(0) }}>清空</Button>
              </Space>
            )}
          />
        )}
        <ImageUploadStatus files={[]} uploading={appendUploading} percent={appendProgress} phase={appendPhase} error={appendError} />
        <Alert type="info" showIcon message="追加图片会记录为手动上传来源" description="手动图片不继承视频时间戳；原视频帧、抽帧参数和来源分组保持不变。" style={{ marginTop: 16 }} />
      </Modal>

      <Modal
        title={`向批次 ${selectedBatchId ?? ''} 追加视频抽帧`}
        open={appendVideoVisible}
        confirmLoading={appendVideoUploading}
        okText={appendVideoUploading ? `正在上传 ${appendVideoProgress}%` : '上传并开始抽帧'}
        okButtonProps={{ disabled: appendVideoFiles.length === 0 }}
        closable={!appendVideoUploading}
        maskClosable={!appendVideoUploading}
        onOk={() => void appendVideos()}
        onCancel={() => { if (!appendVideoUploading) { setAppendVideoVisible(false); setAppendVideoFiles([]); setAppendVideoProgress(0) } }}
      >
        <AntUpload.Dragger
          multiple
          accept=".mp4,.avi,.mov,.mkv,.wmv,.flv,.webm,.m4v"
          beforeUpload={() => false}
          fileList={appendVideoFiles.map((file, index) => ({ uid: `${index}-${file.name}`, name: file.name, status: 'done', originFileObj: file } as any))}
          onChange={({ fileList }) => {
            const files = fileList.map((item) => item.originFileObj).filter(Boolean) as File[]
            const error = uploadLimitError(files, 'video')
            if (error) message.error(error)
            else setAppendVideoFiles(files)
          }}
          onRemove={(file) => { setAppendVideoFiles((items) => items.filter((item) => item.name !== file.name)); return true }}
          disabled={appendVideoUploading}
        >
          <p className="ant-upload-drag-icon"><Video size={38} /></p>
          <p>拖入视频或点击选择</p>
          <p className="ant-upload-hint">只抽取本次上传且内容不重复的视频；文件会上传到云端受管目录</p>
        </AntUpload.Dragger>
        <Row gutter={16} style={{ marginTop: 16 }}>
          <Col span={12}>
            <label>抽帧间隔（秒）</label>
            <InputNumber min={0.1} step={0.1} value={appendVideoInterval} onChange={(value) => setAppendVideoInterval(value ?? 1)} style={{ width: '100%', marginTop: 6 }} disabled={appendVideoUploading} />
          </Col>
          <Col span={12}>
            <label>JPEG 质量</label>
            <InputNumber min={1} max={100} value={appendVideoQuality} onChange={(value) => setAppendVideoQuality(value ?? 95)} style={{ width: '100%', marginTop: 6 }} disabled={appendVideoUploading} />
          </Col>
        </Row>
        <Row gutter={16} style={{ marginTop: 12 }}>
          <Col span={12}>
            <label>从第几秒开始（可不填）</label>
            <InputNumber min={0} step={0.5} value={appendVideoStartSeconds} onChange={setAppendVideoStartSeconds} placeholder="从头开始" style={{ width: '100%', marginTop: 6 }} disabled={appendVideoUploading} />
          </Col>
          <Col span={12}>
            <label>到第几秒结束（可不填）</label>
            <InputNumber min={0.1} step={0.5} value={appendVideoEndSeconds} onChange={setAppendVideoEndSeconds} placeholder="一直到结尾" style={{ width: '100%', marginTop: 6 }} disabled={appendVideoUploading} />
          </Col>
        </Row>
        <div style={{ marginTop: 12 }}>
          <label>每个视频最多抽几张（可不填）</label>
          <InputNumber min={1} step={10} precision={0} value={appendVideoMaxFrames} onChange={setAppendVideoMaxFrames} placeholder="不限" style={{ width: '100%', marginTop: 6 }} disabled={appendVideoUploading} />
          <p className="muted" style={{ margin: '6px 0 0' }}>长视频建议填上，避免一次生成几千张待筛图片。开始/结束时间按每个视频自己的时间轴计算。</p>
        </div>
        {appendVideoUploading && <><Progress percent={appendVideoProgress} size="small" style={{ marginTop: 16 }} /><p aria-live="polite">{appendVideoPhase === 'renewing' ? '登录凭证已过期，正在续期并重新上传…' : appendVideoPhase === 'processing' ? '上传完成，正在提交后台处理，请稍候' : `正在上传 ${appendVideoProgress}%`}</p></>}
        {appendVideoError && <Alert type="error" showIcon message="追加视频失败" description={appendVideoError} />}
        <Alert
          type="info"
          showIcon
          message="新抽取图片默认进入待筛选状态"
          description="已有图片、筛选状态和标注保持不变；已经发布的数据集版本不会自动改变。"
          style={{ marginTop: 16 }}
        />
      </Modal>

      <Drawer title={`图片回收站（${recycleSummary.item_count}）`} width="min(920px, 94vw)" open={recycleOpen} onClose={() => setRecycleOpen(false)} extra={<Button danger disabled={!recycleSummary.item_count} onClick={purgeExpired}>清理过期内容</Button>}>
        <Alert type="info" showIcon message="图片与原标注保留 7 天" description={`当前占用 ${formatRecycleBytes(recycleSummary.total_bytes)}。恢复后回到原批次；永久删除不会影响已经发布的不可变数据集版本。`} style={{ marginBottom: 16 }} />
        <Table<RecycledFrameSummary> rowKey="id" loading={recycleLoading} dataSource={recycleItems} pagination={false} size="small" scroll={{ x: 760 }} columns={[
          { title: '预览', width: 92, render: (_, item) => <img className="recycle-thumbnail" src={api.getFrameAssetUrl(item.stored_path)} alt={item.filename} loading="lazy" /> },
          { title: '图片', dataIndex: 'filename', ellipsis: true, render: (value, item) => <div><strong>{value}</strong><div className="muted">原批次：{item.batch_id}</div></div> },
          { title: '原标注', dataIndex: 'has_annotation', width: 90, render: (value) => value ? <Tag color="green">已保留</Tag> : <Tag>无</Tag> },
          { title: '大小', dataIndex: 'size_bytes', width: 85, render: formatRecycleBytes },
          { title: '自动清理时间', dataIndex: 'purge_after', width: 150, render: formatRecycleExpiry },
          { title: '操作', width: 145, fixed: 'right', render: (_, item) => <Space><Button size="small" onClick={() => void restoreFrame(item.id)}>恢复</Button><Button size="small" danger onClick={() => purgeFrame(item.id)}>永久删除</Button></Space> },
        ]} />
        {recycleTotal > 0 && <div className="frame-pagination"><Pagination current={recyclePage} pageSize={20} total={recycleTotal} showSizeChanger={false} showTotal={(total) => `共 ${total} 张`} onChange={(nextPage) => void loadRecycle(nextPage)} /></div>}
      </Drawer>

      {/* Import annotations Modal */}
      <Modal
        title="导入 Roboflow 标注 ZIP 归档"
        open={importVisible}
        confirmLoading={uploadingAnnotations}
        okText={uploadingAnnotations ? (annotationUploadProgress >= 100 ? '服务器正在解压与校验' : `正在上传 ${annotationUploadProgress}%`) : '上传并校验'}
        okButtonProps={{ disabled: !annotationZip }}
        closable={!uploadingAnnotations}
        maskClosable={!uploadingAnnotations}
        onCancel={() => { if (!uploadingAnnotations) { setImportVisible(false); setAnnotationZip(null); setAnnotationUploadProgress(0); importForm.resetFields() } }}
        onOk={() => importForm.submit()}
        destroyOnHidden
      >
        <Form form={importForm} layout="vertical" onFinish={handleImportSubmit}>
          <Form.Item name="task_id" label="所绑定的业务任务 ID" rules={[{ required: true, message: '请选择关联任务' }]}>
            <Select placeholder="选择绑定的任务契约">
              {props.tasks.map((t) => (
                <Select.Option key={t.id} value={t.id}>{taskQualifiedName(t)}</Select.Option>
              ))}
            </Select>
          </Form.Item>
          <Form.Item label="Roboflow 标注 ZIP" extra="单个 ZIP 作为一次请求上传，总大小不得超过网关 20 GB 限制；上传前请确认服务器有足够剩余磁盘空间。" required>
            <AntUpload.Dragger
              accept=".zip,application/zip"
              maxCount={1}
              beforeUpload={(file) => { const error = uploadLimitError([file], 'archive'); if (error) { message.error(error); return AntUpload.LIST_IGNORE } setAnnotationZip(file); return false }}
              onRemove={() => { setAnnotationZip(null); return true }}
              fileList={annotationZip ? [annotationZip as any] : []}
              disabled={uploadingAnnotations}
            >
              <p><Upload size={24} /></p>
              <p>点击或拖拽 ZIP 文件到这里</p>
            </AntUpload.Dragger>
            {uploadingAnnotations && <Progress percent={annotationUploadProgress} size="small" style={{ marginTop: 12 }} />}
            {uploadingAnnotations && annotationUploadProgress >= 100 && <Alert type="info" showIcon message="文件传输完成，服务器正在解压并校验图片、标签和标注几何" style={{ marginTop: 12 }} />}
          </Form.Item>
          <Form.Item name="project" label="Roboflow 项目名称 (Project Name)" rules={[{ required: true, message: '请输入项目名称' }]}>
            <Input placeholder="例如: signal-light-segmentation" />
          </Form.Item>
          <Form.Item name="provider_version" label="Roboflow 项目导出版号 (Version)" rules={[{ required: true, message: '请输入版本号' }]}>
            <Input placeholder="例如: 1" />
          </Form.Item>
        </Form>
      </Modal>

      {/* Release Dataset Modal */}
      <Modal
        title="发布不可变数据集版本"
        open={releaseVisible}
        onCancel={() => setReleaseVisible(false)}
        onOk={() => releaseForm.submit()}
      >
        <Form form={releaseForm} layout="vertical" onFinish={handleReleaseSubmit}>
          <Form.Item name="task_id" label="所绑定的业务任务 ID" rules={[{ required: true, message: '请选择关联任务' }]}>
            <Select placeholder="选择关联的任务契约">
              {props.tasks.map((t) => (
                <Select.Option key={t.id} value={t.id}>{taskQualifiedName(t)}</Select.Option>
              ))}
            </Select>
          </Form.Item>
          <Form.Item name="annotation_import_id" label="绑定的标注导入 ID (Annotation Import ID)">
            <Input disabled />
          </Form.Item>
          <Form.Item name="display_name" label="数据集名称" rules={[{ required: true, whitespace: true, message: '请输入数据集名称' }, { max: 200, message: '数据集名称不能超过 200 个字符' }]}>
            <Input showCount maxLength={200} placeholder="例如：电梯标识分割数据集" />
          </Form.Item>
          <Form.Item name="version" label="要发布的数据集版本号 (Semantic Version)" rules={[{ required: true, message: '请输入数据集版本' }]}>
            <Input placeholder="例如: 1.0.0" />
          </Form.Item>
        </Form>
      </Modal>
    </div>
  )
}

function DatasetWorkspace({ data, tasks, refreshDashboard, onNavigate }: { data: DatasetReleaseSummary[]; tasks: TaskSummary[]; refreshDashboard: () => void; onNavigate: WorkflowNavigate }) {
  const [uploadOpen, setUploadOpen] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [uploadFiles, setUploadFiles] = useState<File[]>([])
  const [uploadProgress, setUploadProgress] = useState(0)
  const [uploadPhase, setUploadPhase] = useState<UploadPhase>('uploading')
  const [uploadError, setUploadError] = useState('')
  const [uploadForm] = Form.useForm<{ task_id: string; batch_id: string }>()
  const [browseRelease, setBrowseRelease] = useState<DatasetReleaseSummary>()
  const [releaseImages, setReleaseImages] = useState<Array<{ path: string; name: string; size_bytes: number }>>([])
  const [browsing, setBrowsing] = useState(false)
  const [reconciliationOpen, setReconciliationOpen] = useState(false)
  const [reconciliationFindings, setReconciliationFindings] = useState<DatasetReconciliationFinding[]>([])
  const [reconciliationLoading, setReconciliationLoading] = useState(false)
  const [registeringPath, setRegisteringPath] = useState<string>()
  const [compareTarget, setCompareTarget] = useState<DatasetReleaseSummary>()

  const browse = async (release: DatasetReleaseSummary) => {
    setBrowseRelease(release); setBrowsing(true)
    try { setReleaseImages(await api.listDatasetReleaseImages(release.id)) } catch (error) { message.error(error instanceof Error ? error.message : '加载数据集图片失败') } finally { setBrowsing(false) }
  }
  const upload = async () => {
    try {
      const values = await uploadForm.validateFields()
      if (!uploadFiles.length) return message.warning('请选择至少一张图片')
      setUploading(true)
      setUploadProgress(0); setUploadPhase('uploading'); setUploadError('')
      const result = await api.uploadImages(values.task_id, values.batch_id, uploadFiles, setUploadProgress, setUploadPhase)
      setUploadOpen(false); setUploadFiles([]); uploadForm.resetFields(); refreshDashboard()
      Modal.success({
        title: '已上传 ' + result.imported_count + ' 张图片',
        content: <div><p>新建批次的图片已默认保留。请检查筛选结果，再点击“保存并进入原生标注”；不会直接加入已发布的数据集。</p>{result.failures?.length > 0 && <p>另有 {result.failures.length} 张未导入，请查看失败详情。</p>}</div>,
        okText: '前往数据筛选',
        onOk: () => onNavigate('review', { search: reviewHandoffSearch(result.batch_id) }),
      })
      if (result.failures?.length) showImageImportFailures(result.failures, result.imported_count)
    } catch (error) { const failures = imageImportFailures(error); const detail = error instanceof Error ? error.message : '图片上传失败，请重试'; setUploadError(detail); if (failures) showImageImportFailures(failures, 0); else message.error(detail) } finally { setUploading(false) }
  }

  const scanReleases = async (open = true) => {
    if (open) setReconciliationOpen(true)
    try { setReconciliationLoading(true); setReconciliationFindings(await api.reconcileDatasetReleases()) }
    catch (error) { message.error(error instanceof Error ? error.message : '数据集存储检查失败') }
    finally { setReconciliationLoading(false) }
  }
  const registerOrphan = (finding: DatasetReconciliationFinding) => Modal.confirm({
    title: '重新注册这个数据集版本？',
    content: <div><p>将根据已验证的清单恢复数据库记录，不会复制、覆盖或修改数据集文件。</p><code>{finding.release_path}</code></div>,
    okText: '重新注册',
    onOk: async () => {
      try { setRegisteringPath(finding.release_path); await api.registerReconciledDatasetRelease(finding.release_path); await Promise.all([scanReleases(false), Promise.resolve(refreshDashboard())]); message.success('数据集版本已重新注册') }
      catch (error) { message.error(error instanceof Error ? error.message : '重新注册失败'); throw error }
      finally { setRegisteringPath(undefined) }
    },
  })

  const reconciliationCounts = reconciliationFindings.reduce((counts, finding) => {
    counts.total += 1
    if (finding.status === 'healthy') counts.healthy += 1
    else if (finding.status === 'missing_artifacts') counts.missing += 1
    else if (finding.status === 'orphan_directory') counts.orphan += 1
    else counts.invalid += 1
    return counts
  }, { total: 0, healthy: 0, missing: 0, orphan: 0, invalid: 0 })
  const reconciliationPresentation: Record<DatasetReconciliationFinding['status'], { label: string; color: string }> = {
    healthy: { label: '一致', color: 'green' },
    missing_artifacts: { label: '目录缺失', color: 'red' },
    orphan_directory: { label: '未注册目录', color: 'blue' },
    invalid_manifest: { label: '清单异常', color: 'orange' },
    checksum_failed: { label: '校验失败', color: 'red' },
    missing_provenance: { label: '来源缺失', color: 'orange' },
    conflict: { label: '路径冲突', color: 'red' },
  }

  return <div className="stack">
    <section className="panel table-panel"><div className="panel-heading"><div><h2>数据集</h2><p>按数据集分组，展开查看各版本；版本发布后不可变</p></div><Space wrap><Button className="dataset-reconciliation-trigger" icon={<ScanSearch size={15}/>} loading={reconciliationLoading} onClick={() => void scanReleases()}>检查存储一致性</Button><Button type="primary" icon={<Upload size={15} />} onClick={() => setUploadOpen(true)}>上传图片</Button></Space></div><DatasetTreeTable data={data} tasks={tasks} refreshDashboard={refreshDashboard} onBrowse={browse} onCompare={setCompareTarget} /></section>
    <Drawer className="dataset-reconciliation-drawer" title="数据集存储一致性" open={reconciliationOpen} width="min(680px, 100vw)" onClose={() => setReconciliationOpen(false)} extra={<Button icon={<RefreshCw size={14}/>} loading={reconciliationLoading} onClick={() => void scanReleases(false)}>重新检查</Button>}>
      <Alert type="info" showIcon message="检查只读取数据库和发布目录" description="不会自动删除、覆盖或从数据库生成图片。目录缺失时，请从云端、DVC 或备份恢复。" />
      <div className="dataset-reconciliation-summary">
        <div><strong>{reconciliationCounts.total}</strong><span>检查项</span></div><div><strong>{reconciliationCounts.healthy}</strong><span>一致</span></div><div><strong>{reconciliationCounts.missing + reconciliationCounts.orphan}</strong><span>待同步</span></div><div><strong>{reconciliationCounts.invalid}</strong><span>异常</span></div>
      </div>
      {reconciliationLoading && !reconciliationFindings.length ? <div className="dataset-reconciliation-loading"><Spin/><span>正在核对数据库、清单与文件哈希...</span></div> : !reconciliationFindings.length ? <Empty description="没有发现数据集版本" /> : <div className="dataset-reconciliation-list">{reconciliationFindings.map((finding) => {
        const presentation = reconciliationPresentation[finding.status]
        return <div className="dataset-reconciliation-finding" key={finding.key}>
          <div className="dataset-reconciliation-finding-main"><span><Tag color={presentation.color}>{presentation.label}</Tag>{finding.release_id && <strong>{finding.release_id}</strong>}</span><code>{finding.release_path}</code><p>{finding.message}</p></div>
          {finding.allowed_actions.includes('register') && <Button type="primary" loading={registeringPath === finding.release_path} onClick={() => registerOrphan(finding)}>重新注册</Button>}
        </div>
      })}</div>}
    </Drawer>
    <Modal className="image-upload-modal" title="上传待标注图片" open={uploadOpen} confirmLoading={uploading} onCancel={() => { if (!uploading) { setUploadOpen(false); setUploadError('') } }} onOk={() => void upload()} okText="上传图片" width={620}>
      <Form form={uploadForm} layout="vertical" initialValues={{ batch_id: `images-${dayjs().format('YYYYMMDD-HHmm')}` }}>
        <Form.Item name="task_id" label="业务任务" rules={[{ required: true }]}><Select options={tasks.map((task) => ({ value: task.id, label: taskQualifiedName(task) }))} /></Form.Item>
        <Form.Item name="batch_id" label="图片批次 ID" rules={[{ required: true }]}><Input /></Form.Item>
        <AntUpload.Dragger disabled={uploading} multiple accept=".jpg,.jpeg,.png,.bmp,.webp" beforeUpload={() => false} fileList={uploadFiles.map((file, index) => ({ uid: `${index}-${file.name}`, name: file.name, status: 'done', originFileObj: file } as any))} onChange={({ fileList }) => { const files = fileList.map((item) => item.originFileObj).filter(Boolean) as File[]; const { accepted, failures } = partitionImageUploads(files); if (failures.length) showImageSelectionFailures(failures); const error = uploadLimitError(accepted, 'image'); if (error) message.error(error); else setUploadFiles(accepted) }} onRemove={(file) => { setUploadFiles((items) => items.filter((item) => item.name !== file.name)); return true }}><p className="ant-upload-drag-icon"><Images size={38} /></p><p>拖入图片或点击选择</p><p className="ant-upload-hint">{IMAGE_UPLOAD_GUIDANCE}</p></AntUpload.Dragger>
        <ImageUploadStatus files={uploadFiles} uploading={uploading} percent={uploadProgress} phase={uploadPhase} error={uploadError} />
      </Form>
    </Modal>
    <Modal title={browseRelease ? `${formatDatasetReleaseLabel(browseRelease)} · ${releaseImages.length} 张图片` : '数据集图片'} open={Boolean(browseRelease)} footer={null} width="min(1100px, 92vw)" onCancel={() => { setBrowseRelease(undefined); setReleaseImages([]) }}>
      {browseRelease && <ReleaseCoverage releaseId={browseRelease.id} />}
      {browsing ? <Spin /> : releaseImages.length === 0 ? <Empty description="该版本未发现图片" /> : <div className="dataset-image-grid">{releaseImages.map((image) => <a key={image.path} href={api.getDatasetReleaseImageUrl(browseRelease!.id, image.path)} target="_blank" rel="noreferrer"><img src={api.getDatasetReleaseImageUrl(browseRelease!.id, image.path)} alt={image.name} loading="lazy" /><span>{image.name}</span><small>{formatBytes(image.size_bytes)}</small></a>)}</div>}
    </Modal>
    <ReleaseCompareModal target={compareTarget} releases={data} onClose={() => setCompareTarget(undefined)} />
  </div>
}

function ReleaseCompareModal({ target, releases, onClose }: { target?: DatasetReleaseSummary; releases: DatasetReleaseSummary[]; onClose: () => void }) {
  const [baseId, setBaseId] = useState<string>()
  const [comparison, setComparison] = useState<DatasetReleaseComparison>()
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const candidates = useMemo(() => target
    ? releases
        .filter((release) => release.task_id === target.task_id && release.id !== target.id && release.status === 'published')
        .sort((left, right) => parseServerTime(right.created_at) - parseServerTime(left.created_at))
    : [], [target, releases])

  const load = async (baseReleaseId: string, targetReleaseId: string) => {
    setLoading(true); setError('')
    try { setComparison(await api.compareDatasetReleases(baseReleaseId, targetReleaseId)) }
    catch (reason) { setComparison(undefined); setError(reason instanceof Error ? reason.message : '版本对比失败') }
    finally { setLoading(false) }
  }

  useEffect(() => {
    if (!target) return
    const baseline = candidates[0]
    setBaseId(baseline?.id)
    setComparison(undefined)
    setError('')
    if (baseline) void load(baseline.id, target.id)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [target?.id])

  return <Modal
    title={target ? `版本对比 · v${target.version}` : '版本对比'}
    open={Boolean(target)}
    footer={null}
    width="min(1020px, 96vw)"
    onCancel={onClose}
  >
    {!candidates.length
      ? <Empty description="这个任务只有一个已发布版本，没有可对比的基线" />
      : <>
          <div className="release-compare-toolbar">
            <span>基线版本</span>
            <Select
              style={{ minWidth: 260 }}
              value={baseId}
              options={candidates.map((release) => ({ value: release.id, label: `v${release.version} · ${formatDatasetReleaseLabel(release)}` }))}
              onChange={(value) => { setBaseId(value); if (target) void load(value, target.id) }}
            />
            <span className="release-compare-arrow">→ 目标 v{target?.version}</span>
          </div>
          {loading ? <div className="release-compare-loading"><Spin /><span>正在比对两个版本的图片与标注…</span></div>
            : error ? <Alert type="error" showIcon message="对比失败" description={error} />
            : comparison ? <ReleaseComparisonBody comparison={comparison} />
            : null}
        </>
    }
  </Modal>
}

function ReleaseComparisonBody({ comparison }: { comparison: DatasetReleaseComparison }) {
  const summary = comparison.summary
  const changed = summary.added + summary.removed + summary.image_changed + summary.label_changed + summary.split_changed
  const delta = (value: number) => value === 0
    ? <span className="release-compare-delta">0</span>
    : <span className={`release-compare-delta ${value > 0 ? 'is-positive' : 'is-negative'}`}>{value > 0 ? `+${value}` : value}</span>
  const sampleNames = (items: DatasetComparisonSample[], truncated?: boolean) => items.length === 0
    ? <span className="release-compare-empty">无</span>
    : <div className="release-compare-names">{items.slice(0, 20).map((item) => <Tag key={item.image_name}>{item.image_name}</Tag>)}{items.length > 20 && <span className="release-compare-more">还有 {items.length - 20} 张</span>}{truncated && <span className="release-compare-more">（列表已截断）</span>}</div>

  return <div className="release-compare-body">
    <Descriptions size="small" bordered column={4}>
      <Descriptions.Item label="样本数">{comparison.base.sample_count} → {comparison.target.sample_count}</Descriptions.Item>
      <Descriptions.Item label="新增图片">{summary.added}</Descriptions.Item>
      <Descriptions.Item label="移出图片">{summary.removed}</Descriptions.Item>
      <Descriptions.Item label="图片内容变了">{summary.image_changed}</Descriptions.Item>
      <Descriptions.Item label="标注改了">{summary.label_changed}</Descriptions.Item>
      <Descriptions.Item label="划分变了">{summary.split_changed}</Descriptions.Item>
      <Descriptions.Item label="未变化">{summary.unchanged}</Descriptions.Item>
      <Descriptions.Item label="缺失标签">{comparison.base.missing_labels} → {comparison.target.missing_labels}</Descriptions.Item>
    </Descriptions>
    {comparison.class_names_changed && <Alert className="release-compare-alert" type="warning" showIcon message="两个版本的类别定义不同" description="类别数量或名称有变化，下表按 class_id 对齐统计，请确认类别顺序一致。" />}
    {changed === 0 && <Alert className="release-compare-alert" type="info" showIcon message="两个版本内容一致" description="图片集合、图片内容、标注和划分都没有变化。" />}

    <div className="release-compare-grid">
      <section>
        <h4>各划分变化</h4>
        <Table
          rowKey="split"
          size="small"
          pagination={false}
          dataSource={comparison.split_summary}
          columns={[
            { title: '划分', dataIndex: 'split' },
            { title: '基线', dataIndex: 'base_images', width: 70 },
            { title: '目标', dataIndex: 'target_images', width: 70 },
            { title: '新增', key: 'added', width: 70, render: (_, row) => delta(row.added) },
            { title: '移出', key: 'removed', width: 70, render: (_, row) => delta(-row.removed) },
          ]}
        />
      </section>
      <section>
        <h4>各类别标注框数</h4>
        <Table
          rowKey="class_id"
          size="small"
          pagination={false}
          dataSource={comparison.classes}
          columns={[
            { title: '类别', dataIndex: 'class_name' },
            { title: '基线', dataIndex: 'base_boxes', width: 80 },
            { title: '目标', dataIndex: 'target_boxes', width: 80 },
            { title: '变化', key: 'delta', width: 80, render: (_, row) => delta(row.delta) },
          ]}
        />
      </section>
    </div>

    <div className="release-compare-changes">
      <div><h4>新增图片（{summary.added}）</h4>{sampleNames(comparison.added, comparison.truncated.added)}</div>
      <div><h4>移出图片（{summary.removed}）</h4>{sampleNames(comparison.removed, comparison.truncated.removed)}</div>
      <div><h4>图片内容变了（{summary.image_changed}）</h4>{sampleNames(comparison.image_changed, comparison.truncated.image_changed)}</div>
      <div>
        <h4>标注改了（{summary.label_changed}）</h4>
        {comparison.label_changed.length === 0
          ? <span className="release-compare-empty">无</span>
          : <div className="release-compare-names">{comparison.label_changed.slice(0, 20).map((item) => <Tag key={item.image_name}>{item.image_name}（{item.base_box_count} → {item.target_box_count} 框）</Tag>)}{comparison.label_changed.length > 20 && <span className="release-compare-more">还有 {comparison.label_changed.length - 20} 张</span>}</div>}
      </div>
    </div>
  </div>
}

function ReleasesTable({ data, tasks = [], compact = false, refreshDashboard, onBrowse }: { data: DatasetReleaseSummary[]; tasks?: TaskSummary[]; compact?: boolean; refreshDashboard?: () => void; onBrowse?: (release: DatasetReleaseSummary) => void }) {
  const isMobile = useMobileViewport()
  const taskLabel = (taskId: string) => {
    const task = tasks.find((item) => item.id === taskId)
    return task ? taskDisplayName(task) : taskId
  }
  const deleteRelease = (record: DatasetReleaseSummary, mode: 'record' | 'artifacts' | 'cascade') => {
    const cascade = mode === 'cascade'
    const deleteArtifacts = mode !== 'record'
    Modal.confirm({
      title: cascade ? '级联删除整个数据链路？' : deleteArtifacts ? '永久删除数据集版本？' : '删除数据集版本？',
      content: cascade ? '将永久删除该数据集及其训练、模型、推理历史和全部产物。此操作不可恢复。' : deleteArtifacts ? '数据集发布目录会被永久清理；存在下游引用时操作会被阻止。' : '被训练或模型引用时会拒绝删除。',
      okText: cascade ? '确认级联删除' : '确认删除',
      okButtonProps: { danger: true },
      onOk: async () => {
        try {
          await api.deleteDatasetRelease(record.id, deleteArtifacts, cascade)
          refreshDashboard?.()
          message.success(cascade ? '数据集及全部下游已删除' : deleteArtifacts ? '数据集版本和文件已删除' : '数据集版本已删除')
        } catch (error) {
          message.error(error instanceof Error ? error.message : '删除版本失败')
          throw error
        }
      },
    })
  }
  const columns: ColumnsType<DatasetReleaseSummary> = [
    { title: '数据集名称', dataIndex: 'display_name', render: (value, record) => <strong>{value || record.task_id}</strong> },
    { title: '版本', dataIndex: 'version', render: (value) => <strong>v{value}</strong> },
    { title: '任务', dataIndex: 'task_id', render: (value: string) => <span title={value}>{taskLabel(value)}</span> },
    { title: '状态', dataIndex: 'status', render: (value) => <Tag color={value === 'published' ? 'green' : 'orange'}>{value}</Tag> },
    { title: '数据划分', key: 'split', render: (_, record) => <span className="release-split-summary">{formatReleaseSplit(record)}</span> },
    ...(!compact ? [{ title: '路径', dataIndex: 'release_path', ellipsis: true }] : []),
    { title: '发布时间', dataIndex: 'created_at', render: (value) => formatBeijingDateTime(value, 'YYYY-MM-DD') },
    ...((!compact || onBrowse) ? [{ title: '操作', key: 'actions', render: (_: unknown, record: DatasetReleaseSummary) => <Space>{onBrowse && <Button size="small" icon={<Eye size={13} />} onClick={() => onBrowse(record)}>查看图片</Button>}<Tooltip title="删除版本记录，保留数据文件"><Button danger size="small" icon={<Trash2 size={13} />} onClick={() => Modal.confirm({ title:'删除数据集版本？', content:'被训练或模型引用时会拒绝删除。', okButtonProps:{danger:true}, onOk:async()=>{try{await api.deleteDatasetRelease(record.id,false);refreshDashboard?.();message.success('数据集版本已删除')}catch(error){message.error(error instanceof Error?error.message:'删除版本失败');throw error}} })} /></Tooltip><Tooltip title="删除版本并清理发布目录"><Button danger size="small" icon={<Trash2 size={13} />} onClick={() => Modal.confirm({ title:'永久删除数据集版本？', content:'数据集发布目录会被永久清理；存在下游引用时操作会被阻止。', okButtonProps:{danger:true}, onOk:async()=>{try{await api.deleteDatasetRelease(record.id,true);refreshDashboard?.();message.success('数据集版本和文件已删除')}catch(error){message.error(error instanceof Error?error.message:'删除版本失败');throw error}} })} /></Tooltip><Tooltip title="删除数据集、训练、模型、推理历史和全部产物"><Button danger size="small" type="primary" icon={<Trash2 size={13} />} onClick={() => Modal.confirm({ title:'级联删除整个数据链路？', content:'将永久删除该数据集及其训练、模型、推理历史和全部产物。此操作不可恢复。', okText:'确认级联删除', okButtonProps:{danger:true}, onOk:async()=>{try{await api.deleteDatasetRelease(record.id,true,true);refreshDashboard?.();message.success('数据集及全部下游已删除')}catch(error){message.error(error instanceof Error?error.message:'级联删除失败');throw error}} })} /></Tooltip></Space> }] : []),
  ]
  const table = isMobile ? <div className="mobile-release-list mobile-record-list">{data.map((release) => <MobileRecordCard
    key={release.id}
    title={release.display_name || release.task_id}
    subtitle={`v${release.version} · ${taskLabel(release.task_id)}`}
    status={<Tag color={release.status === 'published' ? 'green' : 'orange'}>{release.status}</Tag>}
    metadata={[["数据划分", formatReleaseSplit(release)], ["发布时间", formatBeijingDateTime(release.created_at, 'YYYY-MM-DD')]]}
    metric={release.release_path}
    onClick={() => onBrowse?.(release)}
    actions={<><Button size="small" icon={<Eye size={13} />} disabled={!onBrowse} onClick={() => onBrowse?.(release)}>查看图片</Button><Dropdown trigger={['click']} menu={{ items: [{ key: 'record', label: '删除版本记录', danger: true }, { key: 'artifacts', label: '删除版本和目录', danger: true }, { key: 'cascade', label: '级联删除全部下游', danger: true }], onClick: ({ key }) => deleteRelease(release, key as 'record' | 'artifacts' | 'cascade') }}><Button size="small" danger icon={<MoreHorizontal size={13} />}>删除与清理</Button></Dropdown></>}
  />)}</div> : <Table rowKey="id" size={compact ? 'small' : 'middle'} columns={columns} dataSource={data} pagination={false} />
  return compact ? table : <DataPanel title="数据集版本" subtitle="校验、校验和与 DVC 状态">{table}</DataPanel>
}

function DataPanel({ title, subtitle, children }: { title: string; subtitle: string; children: React.ReactNode }) {
  return <section className="panel table-panel"><div className="panel-heading"><div><h2>{title}</h2><p>{subtitle}</p></div></div>{children}</section>
}

export default App
