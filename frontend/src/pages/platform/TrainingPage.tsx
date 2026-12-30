import { useAuth } from '../../auth/AuthContext'
import { useCallback, useEffect, useRef, useState } from 'react'
import { Alert, Button, Drawer, Dropdown, Empty, Form, Input, message, Modal, Pagination, Progress, Select, Space, Spin, Tabs, Tooltip } from 'antd'
import { Bell, BellOff, Box, ChevronRight, MoreHorizontal, Pencil, Play, Plus, RefreshCw, Square } from 'lucide-react'

import { ApiError, api, type DatasetClassCoverage, type TrainingWeightCandidate, type TrainingWeightMapping, type TrainingResourceCleanupResult, type TrainingRunCountsApiResponse, type TrainingRunDetailsApiResponse, type TrainingStorageErrorDetail } from '../../api'
import { ClassCoverage } from '../datasets/ClassCoverage'
import { PageHeader } from '../../components/platform/PageHeader'
import { StatusTag } from '../../components/platform/StatusTag'
import { TaskTag } from '../../components/platform/TaskTag'
import { platformRepository } from '../../platform/repository'
import { mapTrainingRun } from '../../platform/apiTrainingRepository'
import type { CreateTrainingRunInput, TaskType, TrainingRun } from '../../platform/types'
import { formatDatasetReleaseLabel } from '../datasets/datasetReleasePresentation'
import { TrainingOverviewTab } from './training/TrainingOverviewTab'
import { TrainingChartsTab } from './training/TrainingChartsTab'
import { TrainingResultsTab } from './training/TrainingResultsTab'
import { TrainingArtifactsTab } from './training/TrainingArtifactsTab'
import { TrainingLogsTab } from './training/TrainingLogsTab'
import { TrainingCreationDrawer } from './training/TrainingCreationDrawer'
import { earlyStopSummary, runVerdict } from './training/trainingDetails'
import { phaseLabel } from '../../components/platform/statusPresentation'
import { executeTrainingResourceCleanup, TrainingResourceCleanup } from './training/TrainingResourceCleanup'
import { normalizeCpuTrainingValues } from './training/trainingResourcePolicy'
import { suggestedRunName } from './training/trainingFormDefaults'
import { createRequestId } from '../../requestId'
import { useMobileViewport } from '../../responsive/useMobileViewport'
import { weightMappingError, weightMappingKey } from './training/weightSourcePresentation'
import { nextPatchVersion } from './modelVersioning'
import { startAdaptivePolling } from '../../polling'
import {
  metricText,
  progressSummary,
  groupVisibleTrainingRuns,
  trainingStatusGroup,
  type TrainingFilterKey,
} from './training/trainingQueuePresentation'
import {
  cardActions,
  configSummary,
  createdLabel,
  datasetLabel,
  statusNote,
} from './training/trainingRunCardPresentation'
import { initialTrainingHandoffValues, parseTrainingHandoff } from '../../workflowHandoff'

const taskOptions = ['detect', 'segment'].map((value) => ({ value, label: value === 'segment' ? '分割任务' : '检测任务' }))
const filterTabs: Array<{ key: TrainingFilterKey; label: string }> = [
  { key: 'all', label: '全部' },
  { key: 'active', label: '进行中' },
  { key: 'done', label: '已完成' },
  { key: 'problem', label: '未成功' },
]
function isTrainingStorageError(detail: unknown): detail is TrainingStorageErrorDetail {
  return Boolean(detail && typeof detail === 'object' && (detail as { code?: unknown }).code === 'insufficient_training_storage')
}

const PAGE_SIZE = 20
const emptyCounts: TrainingRunCountsApiResponse = { all: 0, active: 0, done: 0, problem: 0, training: 0, queued: 0 }

interface TrainingPageData {
  items: TrainingRun[]
  total: number
  counts: TrainingRunCountsApiResponse
  latestCompleted?: TrainingRun
}

export default function TrainingPage() {
  const { user } = useAuth()
  const isMobile = useMobileViewport()
  const requestedReleaseId = useRef(parseTrainingHandoff(window.location.search)).current
  const handoffOpened = useRef(false)
  const [handoffError, setHandoffError] = useState('')
  const [pageData, setPageData] = useState<TrainingPageData>({ items: [], total: 0, counts: emptyCounts })
  const [pageNo, setPageNo] = useState(1)
  const [loading, setLoading] = useState(true)
  const [task, setTask] = useState<TaskType>()
  const [filter, setFilter] = useState<TrainingFilterKey>('all')
  const [search, setSearch] = useState('')
  const [searchInput, setSearchInput] = useState('')
  const [createOpen, setCreateOpen] = useState(false)
  const [selected, setSelected] = useState<TrainingRun>()
  const [registerRun, setRegisterRun] = useState<TrainingRun>()
  const [releases, setReleases] = useState<Awaited<ReturnType<typeof api.releases>>>([])
  const [tasks, setTasks] = useState<Awaited<ReturnType<typeof api.tasks>>>([])
  const [details, setDetails] = useState<TrainingRunDetailsApiResponse>()
  const [detailsLoading, setDetailsLoading] = useState(false)
  const [weightMode, setWeightMode] = useState<'official' | 'history' | 'upload'>('official')
  const useCustomWeight = weightMode === 'upload'
  const [weightRef, setWeightRef] = useState('')
  const [candidates, setCandidates] = useState<TrainingWeightCandidate[]>([])
  const [candidateError, setCandidateError] = useState('')
  const [candidatesLoading, setCandidatesLoading] = useState(false)
  const [mapping, setMapping] = useState<TrainingWeightMapping>()
  const [mappingError, setMappingError] = useState('')
  const [mappingConfirmed, setMappingConfirmed] = useState(false)
  const [checkedMappingKey, setCheckedMappingKey] = useState('')
  const checkedWeightFile = useRef<File | null>(null)
  const [customWeightFile, setCustomWeightFile] = useState<File | null>(null)
  const [weightUploadProgress, setWeightUploadProgress] = useState(0)
  const [recoveryPending, setRecoveryPending] = useState(false)
  const [storageFailure, setStorageFailure] = useState<TrainingStorageErrorDetail>()
  const [cleanupPending, setCleanupPending] = useState(false)
  const [cleanupResult, setCleanupResult] = useState<TrainingResourceCleanupResult | null>(null)
  const [noteEditorOpen, setNoteEditorOpen] = useState(false)
  const [noteDraft, setNoteDraft] = useState('')
  const [noteSaving, setNoteSaving] = useState(false)
  // Training can outlast the time the user spends on this page, so the shell
  // notifier asks for the browser's permission here, on a click of its own.
  const [notificationPermission, setNotificationPermission] = useState<NotificationPermission | 'unsupported'>(() =>
    typeof Notification === 'undefined' ? 'unsupported' : Notification.permission,
  )
  // The training runs on this machine, so its GPU is what the creation form's
  // VRAM suggestion has to be based on.
  const [gpu, setGpu] = useState<{ name: string | null; memoryGb: number | null } | null>(null)
  useEffect(() => {
    let alive = true
    api.health().then((status) => {
      if (!alive || !status.gpu?.available) return
      const bytes = status.gpu.memory_bytes
      setGpu({ name: status.gpu.device, memoryGb: bytes ? bytes / 1024 ** 3 : null })
    }).catch(() => {})
    return () => { alive = false }
  }, [])
  const [form] = Form.useForm<CreateTrainingRunInput>()
  const [modelForm] = Form.useForm<{ name: string; version: string }>()
  const selectedClasses = Form.useWatch('selectedClasses', { form, preserve: true }) ?? []
  const activeTask = Form.useWatch('task', { form, preserve: true }) ?? 'detect'
  const activeDevice = Form.useWatch('device', { form, preserve: true }) ?? 'cpu'
  const activePreset = Form.useWatch('presetId', { form, preserve: true }) ?? 'cpu-balanced'
  const selectedReleaseId = Form.useWatch('datasetReleaseId', { form, preserve: true })
  const classAliases = Form.useWatch('classAliases', { form, preserve: true }) ?? {}
  const classesKey = JSON.stringify(selectedClasses)
  const aliasesKey = JSON.stringify(Object.fromEntries(Object.entries(classAliases).filter(([name]) => selectedClasses.includes(name))))
  const selectedCandidate = candidates.find((candidate) => `${candidate.source}:${candidate.id}` === weightRef)
  useEffect(() => {
    let active = true
    setCandidates([]); setWeightRef(''); setCandidateError(''); setCandidatesLoading(Boolean(selectedReleaseId))
    if (selectedReleaseId) void api.getTrainingWeightCandidates(selectedReleaseId).then((rows) => { if (active) setCandidates(rows) }).catch((error) => { if (active) setCandidateError(error instanceof Error ? error.message : '权重候选加载失败') }).finally(() => { if (active) setCandidatesLoading(false) })
    return () => { active = false }
  }, [selectedReleaseId])
  useEffect(() => {
    let active = true
    setMapping(undefined); setMappingError(''); setMappingConfirmed(false); setCheckedMappingKey(''); checkedWeightFile.current = null
    if (selectedReleaseId && ((weightMode === 'history' && selectedCandidate) || (weightMode === 'upload' && customWeightFile))) {
      const key = weightMappingKey(selectedReleaseId, JSON.parse(classesKey), JSON.parse(aliasesKey), weightMode, weightRef, customWeightFile)
      const input = { dataset_release_id: selectedReleaseId, selected_classes: JSON.parse(classesKey), class_aliases: JSON.parse(aliasesKey) }
      const request = weightMode === 'upload' ? api.checkTrainingWeightMappingUpload(input, customWeightFile!) : api.checkTrainingWeightMapping({ ...input, base_weight_source: selectedCandidate!.source, base_weight_ref: selectedCandidate!.id })
      void request.then((value) => { if (active) { setMapping(value); setCheckedMappingKey(key); checkedWeightFile.current = customWeightFile } }).catch((error) => { if (active) setMappingError(error instanceof Error ? error.message : '类别映射检查失败') })
    }
    return () => { active = false }
  }, [selectedReleaseId, weightMode, weightRef, candidates, customWeightFile, classesKey, aliasesKey])

  const [coverage, setCoverage] = useState<DatasetClassCoverage>()
  const [coverageError, setCoverageError] = useState('')
  useEffect(() => {
    let active = true
    setCoverage(undefined); setCoverageError('')
    if (selectedReleaseId) void api.datasetClassCoverage(selectedReleaseId).then((value) => { if (active) setCoverage(value) }).catch((error) => { if (active) setCoverageError(error instanceof Error ? error.message : '覆盖统计加载失败') })
    return () => { active = false }
  }, [selectedReleaseId])
  const selectedDatasetTaskId = releases.find((release) => release.id === selectedReleaseId)?.task_id
  const creationTasks = selectedDatasetTaskId ? tasks.filter((item) => item.id === selectedDatasetTaskId) : tasks
  const datasetOptions = releases.map((release) => ({ value: release.id, label: formatDatasetReleaseLabel(release) }))

  const fetchPage = useCallback(async (): Promise<TrainingPageData> => {
    const response = await api.listTrainingRunPage({
      group: filter,
      taskType: task === 'detect' || task === 'segment' ? task : undefined,
      search: search || undefined,
      limit: PAGE_SIZE,
      offset: (pageNo - 1) * PAGE_SIZE,
    })
    return {
      items: response.items.map(mapTrainingRun),
      total: response.total,
      counts: response.counts,
      latestCompleted: response.latest_completed ? mapTrainingRun(response.latest_completed) : undefined,
    }
  }, [filter, task, search, pageNo])
  const applyPageData = useCallback((data: TrainingPageData) => {
    setPageData(data)
    setSelected((current) => current ? data.items.find((run) => run.id === current.id) ?? current : undefined)
  }, [])
  const reload = useCallback(async () => applyPageData(await fetchPage()), [applyPageData, fetchPage])
  const refresh = async () => {
    setLoading(true)
    try {
      await reload()
    } catch (error) {
      message.error(error instanceof Error ? error.message : '加载训练运行失败')
    } finally {
      setLoading(false)
    }
  }
  const requestTrainingNotifications = async () => {
    if (typeof Notification === 'undefined') return
    try {
      const permission = await Notification.requestPermission()
      setNotificationPermission(permission)
      if (permission === 'granted') message.success('训练完成时会发浏览器通知')
      else if (permission === 'denied') message.info('浏览器已拒绝通知；可在地址栏左侧的站点设置里允许')
    } catch {
      message.error('浏览器不支持通知')
    }
  }
  useEffect(() => {
    let active = true
    setLoading(true)
    void fetchPage()
      .then((data) => { if (active) applyPageData(data) })
      .catch((error) => { if (active) message.error(error instanceof Error ? error.message : '加载训练运行失败') })
      .finally(() => { if (active) setLoading(false) })
    return () => { active = false }
  }, [applyPageData, fetchPage])
  // Deleting the last run of a page can leave it empty; step back instead of dead-ending.
  useEffect(() => {
    if (!loading && pageNo > 1 && pageData.items.length === 0) setPageNo(pageData.total === 0 ? 1 : pageNo - 1)
  }, [loading, pageData, pageNo])
  useEffect(() => {
    let active = true
    void Promise.all([api.releases(), api.tasks()])
      .then(([nextReleases, nextTasks]) => {
        if (!active) return
        setReleases(nextReleases.filter((release) => release.status === 'published'))
        setTasks(nextTasks)
        if (requestedReleaseId && !handoffOpened.current) {
          const values = initialTrainingHandoffValues(requestedReleaseId, nextReleases, nextTasks)
          form.resetFields()
          form.setFieldsValue(values)
          setWeightMode('official'); setWeightRef(''); setMappingConfirmed(false)
          setCustomWeightFile(null)
          setStorageFailure(undefined)
          setCreateOpen(true)
          handoffOpened.current = true
          const url = new URL(window.location.href)
          url.searchParams.delete('create')
          url.searchParams.delete('dataset_release_id')
          window.history.replaceState(window.history.state, '', url.pathname + url.search)
        }
      })
      .catch((error) => {
        if (!active) return
        const detail = error instanceof Error ? error.message : '加载数据集版本失败'
        if (requestedReleaseId) setHandoffError(detail)
        else message.error(detail)
      })
    return () => { active = false }
  }, [])
  const hasActiveRuns = pageData.counts.active > 0
  useEffect(() => {
    if (!hasActiveRuns) return
    return startAdaptivePolling(async () => {
      applyPageData(await fetchPage())
    }, {
      foregroundMs: 5000,
      backgroundMs: 20000,
      onError: (error) => message.error(error instanceof Error ? error.message : '刷新训练进度失败'),
    })
  }, [applyPageData, fetchPage, hasActiveRuns])
  useEffect(() => {
    if (!selected) { setDetails(undefined); return }
    setDetailsLoading(true)
    void api.getTrainingRunDetails(selected.id)
      .then(setDetails)
      .catch((error) => message.error(error instanceof Error ? error.message : '加载训练详情失败'))
      .finally(() => setDetailsLoading(false))
  }, [selected?.id, selected?.epoch, selected?.status, selected?.progress])

  const createRun = async (values: CreateTrainingRunInput) => {
    try {
      if (!coverage || coverage.release_id !== values.datasetReleaseId) return message.error(coverageError || '数据集覆盖统计尚未加载')
      const missing = (values.selectedClasses ?? []).filter((name) => !coverage.classes.find((item) => item.class_name === name)?.splits.train.instance_count)
      if (missing.length) return message.error(`类别 ${missing.join('、')} 训练集无实例，请补标注后发布新版本或取消选择这些类别`)
      const selectedAliases = Object.fromEntries(Object.entries(values.classAliases ?? {}).filter(([name]) => (values.selectedClasses ?? []).includes(name)))
      const currentKey = weightMappingKey(values.datasetReleaseId, values.selectedClasses ?? [], selectedAliases, weightMode, weightRef, customWeightFile)
      if (weightMode === 'upload' && customWeightFile !== checkedWeightFile.current) return message.error('请等待类别映射检查完成')
      const weightError = weightMappingError(weightMode, selectedCandidate ? weightRef : '', customWeightFile, mapping, mappingConfirmed, checkedMappingKey, currentKey)
      if (weightError) return message.error(mappingError || weightError)
      const created = useCustomWeight && customWeightFile
        ? mapTrainingRun(await api.createTrainingRunWithWeight({
          name: values.name,
          task_type: values.task,
          dataset_release_id: values.datasetReleaseId,
          base_model: '',
          base_weight_source: 'upload',
          weight_mapping_confirmed: mappingConfirmed,
          epochs: values.epochs,
          batch: values.batch,
          image_size: values.imageSize,
          device: values.device,
          selected_classes: values.selectedClasses ?? [],
          class_aliases: selectedAliases,
          preset_id: values.presetId,
          patience: values.patience,
          optimizer: values.optimizer,
          close_mosaic: values.closeMosaic,
          augment_profile: values.augmentProfile,
          augmentation: values.augmentation,
        }, customWeightFile, setWeightUploadProgress))
        : await platformRepository.createTrainingRun({ ...values, classAliases: selectedAliases, baseModel: weightMode === 'history' ? '' : values.baseModel, baseWeightSource: weightMode === 'history' ? selectedCandidate!.source : 'official', baseWeightRef: weightMode === 'history' ? selectedCandidate!.id : undefined, weightMappingConfirmed: mappingConfirmed })
      message.success(`训练 ${created.name} 已启动`)
      if (created.warnings?.length) message.warning(created.warnings.join('；'))
      setStorageFailure(undefined)
      setCreateOpen(false); form.resetFields(); setCustomWeightFile(null); setWeightMode('official'); setWeightRef(''); setMappingConfirmed(false)
      setFilter('all'); setPageNo(1); void reload(); setSelected(created)
    } catch (error) {
      if (error instanceof ApiError && isTrainingStorageError(error.detail)) setStorageFailure(error.detail)
      message.error(error instanceof Error ? error.message : '创建训练失败')
    } finally {
      setWeightUploadProgress(0)
    }
  }
  const resetCreateDrawer = () => {
    form.resetFields()
    setWeightMode('official'); setWeightRef(''); setMappingConfirmed(false)
    setCustomWeightFile(null)
    setWeightUploadProgress(0)
  }
  const openCreateDrawer = () => {
    resetCreateDrawer()
    setStorageFailure(undefined)
    setCreateOpen(true)
  }
  const closeCreateDrawer = () => {
    setCreateOpen(false)
    resetCreateDrawer()
  }
  const cancelRun = async (run: TrainingRun) => {
    try {
      const next = await platformRepository.cancelTrainingRun(run.id)
      message.info('训练运行已取消'); setSelected(next); await reload()
    } catch (error) {
      message.error(error instanceof Error ? error.message : '取消训练失败')
    }
  }
  const deleteRun = (run: TrainingRun, deleteArtifacts: boolean, cascade = false) => {
    Modal.confirm({
      title: cascade ? '级联删除训练及全部下游？' : deleteArtifacts ? '删除训练记录和产物？' : '删除训练记录？',
      content: cascade ? '将永久删除该训练、由它注册的模型、相关推理历史及全部产物。此操作不可恢复。' : deleteArtifacts ? '训练目录、权重和日志会被永久删除。已被模型引用的训练不可删除。' : '仅删除数据库记录，训练目录和权重仍会保留。',
      okText: cascade ? '确认级联删除' : deleteArtifacts ? '永久删除' : '删除记录',
      okButtonProps: { danger: true },
      cancelText: '取消',
      onOk: async () => {
        try {
          await platformRepository.deleteTrainingRun(run.id, deleteArtifacts, cascade)
          setSelected(undefined)
          await reload()
          message.success(cascade ? '训练及全部下游已删除' : deleteArtifacts ? '训练记录和产物已删除' : '训练记录已删除，产物已保留')
        } catch (error) {
          message.error(error instanceof Error ? error.message : '删除训练失败')
          throw error
        }
      },
    })
  }
  const registerModel = async () => {
    if (!registerRun) return
    try {
      const values = await modelForm.validateFields()
      await api.createModelVersion({ training_run_id: registerRun.id, name: values.name, version: values.version })
      setRegisterRun(undefined)
      modelForm.resetFields()
      message.success('候选模型已注册，可前往模型中心执行门禁和发布')
    } catch (error) {
      message.error(error instanceof Error ? error.message : '注册候选模型失败')
    }
  }
  const openRegisterModel = async (run: TrainingRun) => {
    try {
      const models = await api.listModelVersions()
      const related = models.filter((model) => model.training_run_id === run.id && model.name === run.name)
      setRegisterRun(run)
      modelForm.setFieldsValue({ name: run.name, version: nextPatchVersion(related.map((model) => model.version)) })
    } catch {
      setRegisterRun(run)
      modelForm.setFieldsValue({ name: run.name, version: '1.0.0' })
    }
  }
  const recoverRun = async (mode: 'safe' | 'evaluation' | 'resume') => {
    if (!selected || recoveryPending) return
    setRecoveryPending(true)
    try {
      const response = mode === 'safe'
        ? await api.retryTrainingRun(selected.id, { strategy: 'safe', request_id: createRequestId() })
        : mode === 'resume'
          ? await api.resumeTrainingRun(selected.id, { request_id: createRequestId() })
          : await api.recoverTrainingEvaluation(selected.id)
      const child = mapTrainingRun(response)
      message.success(mode === 'safe'
        ? '已创建安全重试任务'
        : mode === 'resume' ? '已从最后的检查点创建续训任务' : '已创建独立评估恢复任务')
      await reload()
      setSelected(child)
    } catch (error) {
      message.error(error instanceof Error ? error.message : '创建恢复任务失败')
    } finally {
      setRecoveryPending(false)
    }
  }
  // Card-level resume: the list row acts without opening the drawer first.
  const resumeFromCard = async (run: TrainingRun) => {
    if (recoveryPending) return
    setRecoveryPending(true)
    try {
      const child = mapTrainingRun(await api.resumeTrainingRun(run.id, { request_id: createRequestId() }))
      message.success('已从最后的检查点创建续训任务')
      await reload()
      setSelected(child)
    } catch (error) {
      message.error(error instanceof Error ? error.message : '创建续训任务失败')
    } finally {
      setRecoveryPending(false)
    }
  }
  const openNoteEditor = (run: TrainingRun) => {
    setNoteDraft(run.note ?? '')
    setNoteEditorOpen(true)
  }
  const saveNote = async () => {
    if (!selected || noteSaving) return
    setNoteSaving(true)
    try {
      const updated = mapTrainingRun(await api.updateTrainingRunNote(selected.id, noteDraft.trim() || null))
      setSelected(updated)
      // The list row shows the note too; patch it in place instead of refetching a page.
      setPageData((current) => ({
        ...current,
        items: current.items.map((item) => item.id === updated.id ? updated : item),
      }))
      setNoteEditorOpen(false)
      message.success(updated.note ? '备注已保存' : '备注已清空')
    } catch (error) {
      message.error(error instanceof Error ? error.message : '保存备注失败')
    } finally {
      setNoteSaving(false)
    }
  }
  const selectDataset = (releaseId: string) => {
    const release = releases.find((item) => item.id === releaseId)
    const datasetTask = tasks.find((item) => item.id === release?.task_id)
    if (datasetTask) {
      const resourceValues = form.getFieldValue('device') === 'cpu'
        ? normalizeCpuTrainingValues(datasetTask.task_type, {
          batch: form.getFieldValue('batch'),
          imageSize: form.getFieldValue('imageSize'),
        })
        : {}
      form.setFieldsValue({ task: datasetTask.task_type, selectedClasses: datasetTask.classes, classAliases: {}, ...resourceValues })
      if (!String(form.getFieldValue('name') ?? '').trim()) {
        form.setFieldValue('name', suggestedRunName(release, datasetTask.task_type))
      }
    }
  }
  const cleanupResources = async () => {
    try {
      const result = await executeTrainingResourceCleanup(
        api.cleanupTrainingResources,
        setCleanupPending,
        setCleanupResult,
      )
      message.success(`训练资源已释放，共清理 ${(result.released_bytes / 1024 ** 2).toFixed(1)} MiB`)
      await reload()
    } catch (error) {
      message.error(error instanceof Error ? error.message : '训练资源释放失败')
    }
  }

  const counts = pageData.counts
  const activeTotal = counts.active
  const activeHint = counts.training && counts.queued
    ? `${counts.training} 个在跑 · ${counts.queued} 个排队`
    : counts.training
      ? `${counts.training} 个正在训练`
      : counts.queued
        ? `${counts.queued} 个排队等待`
        : '当前没有进行中的任务'
  const completedHint = pageData.latestCompleted ? `最近完成：${pageData.latestCompleted.name}` : '还没有完成的训练'
  const problemHint = counts.problem ? '失败、中断或取消，点开看原因' : '没有失败或中断的记录'
  const pageCount = Math.max(1, Math.ceil(pageData.total / PAGE_SIZE))
  const changeFilter = (key: TrainingFilterKey) => { setFilter(key); setPageNo(1) }
  const changeTask = (value?: TaskType) => { setTask(value); setPageNo(1) }
  const applySearch = (value: string) => { setSearch(value.trim()); setPageNo(1) }
  const isActiveRun = (run: TrainingRun) => ['queued', 'running', 'evaluating', 'exporting', 'verifying'].includes(run.status)
  const selectedDetails = selected && details?.run_id === selected.id ? details : undefined
  const verdict = selected ? runVerdict(selected) : undefined
  const verdictDetail = selected && verdict
    ? selected.status === 'completed' && selectedDetails
      ? earlyStopSummary(selectedDetails.completion, selectedDetails.configuration.patience)
      : verdict.detail
    : ''
  const drawerActions = selected ? <Space size={8}>
    {selected.status === 'completed' && !isMobile && <Button type="primary" icon={<Box size={15} />} onClick={() => void openRegisterModel(selected)}>注册候选模型</Button>}
    {['queued', 'running'].includes(selected.status)
      ? <Button danger icon={<Square size={15} />} title="停止训练" aria-label="停止训练" onClick={() => void cancelRun(selected)}>{isMobile ? null : '停止'}</Button>
      : <Dropdown trigger={['click']} menu={{ items: [{ key: 'record', label: '仅删除训练记录' }, { key: 'artifacts', label: '删除记录并清理训练产物', danger: true }, { key: 'cascade', label: '级联删除全部下游数据', danger: true }], onClick: ({ key }) => deleteRun(selected, key !== 'record', key === 'cascade') }}><Button icon={<MoreHorizontal size={15} />} title="删除与清理" aria-label="删除与清理">{isMobile ? null : '删除与清理'}</Button></Dropdown>}
  </Space> : null

  return <div className="platform-stack training-page">
    {handoffError && <Alert type="error" showIcon message="无法打开新数据集的训练表单" description={handoffError + ' 请检查发布状态后重新进入此页面；未创建任何训练任务。'} />}
    <PageHeader title="训练运行" description="从已发布数据集发起训练，盯住进度和指标，训完直接注册模型。" actions={<Space>
      {notificationPermission === 'default' && <Button icon={<Bell size={16} />} onClick={() => void requestTrainingNotifications()}>训练完成时通知</Button>}
      {notificationPermission === 'granted' && <Tooltip title="训练完成时会发浏览器通知"><Button icon={<Bell size={16} />} aria-label="训练完成通知已开启" /></Tooltip>}
      {notificationPermission === 'denied' && <Tooltip title="浏览器已拒绝通知；可在地址栏左侧的站点设置里允许"><Button disabled icon={<BellOff size={16} />} aria-label="训练完成通知未开启" /></Tooltip>}
      <Button icon={<RefreshCw size={16} />} onClick={() => void refresh()}>刷新</Button>
      <Button type="primary" icon={<Plus size={16} />} onClick={openCreateDrawer}>创建训练</Button>
    </Space>} />

    <div className="training-overview">
      <button type="button" className={`training-overview-card${filter === 'active' ? ' active' : ''}`} onClick={() => changeFilter('active')}>
        <span>进行中</span><strong>{activeTotal}</strong><small>{activeHint}</small>
      </button>
      <button type="button" className={`training-overview-card${filter === 'done' ? ' active' : ''}`} onClick={() => changeFilter('done')}>
        <span>已完成</span><strong>{counts.done}</strong><small>{completedHint}</small>
      </button>
      <button type="button" className={`training-overview-card danger${filter === 'problem' ? ' active' : ''}`} onClick={() => changeFilter('problem')}>
        <span>需要处理</span><strong>{counts.problem}</strong><small>{problemHint}</small>
      </button>
      <button type="button" className="training-overview-card action" onClick={openCreateDrawer}>
        <span>可训练数据集</span><strong>{releases.length}</strong><small>已发布版本 · 点此发起训练</small>
      </button>
    </div>

    <div className="training-toolbar">
      <div className="annotation-status-tabs training-filter-tabs" role="tablist" aria-label="按状态筛选训练">
        {filterTabs.map((tab) => <button
          key={tab.key}
          type="button"
          role="tab"
          aria-selected={filter === tab.key}
          className={filter === tab.key ? 'active' : ''}
          onClick={() => changeFilter(tab.key)}
        >{tab.label} <b>{counts[tab.key]}</b></button>)}
      </div>
      <div className="training-toolbar-side">
        <Input.Search
          allowClear
          placeholder="搜索名称或备注"
          value={searchInput}
          onChange={(event) => {
            const next = event.target.value
            setSearchInput(next)
            if (!next) applySearch('')
          }}
          onSearch={applySearch}
          style={{ width: 220 }}
        />
        <Select allowClear placeholder="全部任务类型" options={taskOptions} value={task} onChange={changeTask} />
      </div>
    </div>

    <section className="platform-panel training-panel">
      <div className="platform-panel-heading">
        <div>
          <h3>训练记录</h3>
          <p>{loading ? '正在加载…' : pageData.total ? `共 ${pageData.total} 条${task ? ` · ${task === 'segment' ? '分割' : '检测'}任务` : ''} · 第 ${pageNo}/${pageCount} 页 · 进行中的任务排在最前，点开任一运行查看曲线、产物与日志` : counts.all ? '当前筛选下没有训练' : '还没有训练记录'}</p>
        </div>
      </div>
      {loading && pageData.total === 0 ? <div className="training-list-loading"><Spin /></div>
        : counts.all === 0 ? <Empty description="还没有训练运行。先选一个已发布的数据集版本，再点右上角「创建训练」。">
          <Button type="primary" icon={<Plus size={16} />} onClick={openCreateDrawer}>创建第一个训练</Button>
        </Empty>
          : pageData.items.length === 0 ? <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="没有符合条件的训练，换个筛选看看。" />
            : <>
              <div className="training-card-list">
                {groupVisibleTrainingRuns(pageData.items).map(({ group, runs }) => {
                  return <section className={`training-list-group training-list-${group}`} key={group}>
                    <div className="training-list-group-heading"><h4>{group === 'active' ? '进行中' : group === 'problem' ? '需要处理' : '已完成'}</h4><span>{runs.length} 条</span></div>
                    <div className="training-list-group-items">{runs.map((run) => {
                  const actions = cardActions(run)
                  return <article
                    key={run.id}
                    className={`training-card group-${trainingStatusGroup(run.status)}${selected?.id === run.id ? ' is-selected' : ''}`}
                    role="button"
                    tabIndex={0}
                    onClick={() => setSelected(run)}
                    onKeyDown={(event) => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); setSelected(run) } }}
                  >
                    <div className="training-card-main">
                      <div className="training-card-head">
                        <StatusTag status={run.status} />
                        <strong title={run.name}>{run.name}</strong>
                        <TaskTag task={run.task} />
                        {run.sourceRunId && run.executionMode !== 'resume' && <span className="training-card-flag">重试</span>}
                        {run.executionMode === 'resume' && <span className="training-card-flag">续训</span>}
                        {run.executionMode === 'evaluate_existing' && <span className="training-card-flag">独立评估</span>}
                      </div>
                      <div className="training-card-meta">
                        <span title={run.datasetReleaseId}>{datasetLabel(run, releases)}</span>
                        <span>{configSummary(run)}</span>
                        <span>创建于 {createdLabel(run.createdAt)}</span>
                      </div>
                      <div className="training-card-progress">
                        <Progress
                          percent={Math.max(0, Math.min(100, Math.round(run.progress)))}
                          size="small"
                          showInfo={false}
                          status={run.status === 'failed' ? 'exception' : run.status === 'completed' ? 'success' : isActiveRun(run) && run.status !== 'queued' ? 'active' : 'normal'}
                          strokeColor={run.status === 'interrupted' || run.status === 'cancelled' ? '#9aa7a2' : undefined}
                        />
                        <span>{Math.round(run.progress)}%</span>
                      </div>
                      <div className="training-card-caption">
                        <span>{progressSummary(run)}</span>
                        <span>{statusNote(run)}</span>
                      </div>
                      {run.note && <div className="training-card-note" title={run.note}><Pencil size={12} />{run.note}</div>}
                    </div>
                    <div className="training-card-side">
                      <div className="training-card-metric">
                        <span>{run.metrics.primaryLabel}</span>
                        <strong>{metricText(run)}</strong>
                      </div>
                      <div className="training-card-actions">
                        {actions.includes('stop') && <Button size="small" danger icon={<Square size={13} />} onClick={(event) => { event.stopPropagation(); void cancelRun(run) }}>停止</Button>}
                        {actions.includes('resume') && <Button size="small" type="primary" ghost loading={recoveryPending} icon={<Play size={13} />} onClick={(event) => { event.stopPropagation(); void resumeFromCard(run) }}>续训</Button>}
                        {actions.includes('register') && <Button size="small" type="primary" ghost icon={<Box size={13} />} onClick={(event) => { event.stopPropagation(); void openRegisterModel(run) }}>注册模型</Button>}
                        {actions.includes('diagnose') && <Button size="small" type="primary" ghost onClick={(event) => { event.stopPropagation(); setSelected(run) }}>查看原因</Button>}
                        {actions.includes('details') && <Button size="small" type="text" icon={<ChevronRight size={14} />} onClick={(event) => { event.stopPropagation(); setSelected(run) }}>详情</Button>}
                      </div>
                    </div>
                  </article>
                    })}</div>
                  </section>
                })}
              </div>
              {pageData.total > PAGE_SIZE && <div className="training-pagination">
                <Pagination
                  current={pageNo}
                  pageSize={PAGE_SIZE}
                  total={pageData.total}
                  showSizeChanger={false}
                  simple={isMobile}
                  onChange={setPageNo}
                  showTotal={(total, range) => `第 ${range[0]}–${range[1]} 条 / 共 ${total} 条`}
                />
              </div>}
            </>}
    </section>
    <footer className="training-page-footer">
      <TrainingResourceCleanup pending={cleanupPending} result={cleanupResult} onCleanup={() => void cleanupResources()} />
    </footer>
    <TrainingCreationDrawer
      canUploadWeight={!user || user.role === 'super_admin'}
      form={form}
      open={createOpen}
      mobile={isMobile}
      releases={datasetOptions.map((item) => ({ id: item.value, label: item.label }))}
      tasks={creationTasks}
      selectedClasses={selectedClasses}
      coverageContent={coverage ? <ClassCoverage coverage={coverage} selected={selectedClasses} weightClasses={mapping?.weight_classes ?? null} /> : selectedReleaseId ? <Alert type={coverageError ? 'error' : 'info'} message={coverageError || '正在加载类别覆盖统计'} /> : null}
      activeTask={activeTask}
      activeDevice={activeDevice}
      activePreset={activePreset}
      gpuName={gpu?.name}
      gpuMemoryGb={gpu?.memoryGb}
      useCustomWeight={useCustomWeight}
      weightMode={weightMode}
      weightRef={weightRef}
      candidates={candidates}
      candidatesLoading={candidatesLoading}
      candidateError={candidateError}
      mapping={mapping}
      mappingError={mappingError}
      mappingConfirmed={mappingConfirmed}
      onWeightRefChange={setWeightRef}
      onMappingConfirmedChange={setMappingConfirmed}
      onWeightSourceChange={(mode) => { setWeightMode(mode); setWeightRef(''); setCustomWeightFile(null); setMappingConfirmed(false) }}
      customWeightFile={customWeightFile}
      weightUploadProgress={weightUploadProgress}
      storageFailure={storageFailure}
      onDatasetChange={selectDataset}
      onWeightModeChange={(custom) => { setWeightMode(custom ? 'upload' : 'official'); setCustomWeightFile(null) }}
      onWeightFileChange={setCustomWeightFile}
      onStorageFailureClose={() => setStorageFailure(undefined)}
      onClose={closeCreateDrawer}
      onSubmit={(values) => void createRun(values)}
    />
    <Drawer className="training-detail-panel mobile-fullscreen-drawer" width={isMobile ? '100%' : 'min(1080px, 94vw)'} title={selected?.name} open={Boolean(selected)} onClose={() => setSelected(undefined)} extra={drawerActions}>
      {selected && verdict && <div className="training-detail-drawer">
        <section className={`training-detail-hero ${verdict.tone}`} aria-label="运行结论">
          <div className="training-detail-hero-copy">
            <div className="training-detail-hero-tags">
              <StatusTag status={selected.status} />
              <TaskTag task={selected.task} />
              <span>{phaseLabel(selected.phase)}</span>
              <span className="training-detail-hero-sep">·</span>
              <span>创建于 {createdLabel(selected.createdAt)}</span>
            </div>
            <strong>{verdict.title}</strong>
            <p>{verdictDetail}</p>
          </div>
          <dl className="training-detail-hero-facts">
            <div><dt>轮次</dt><dd>{selected.epoch} / {selected.epochs}</dd></div>
            <div><dt>用时</dt><dd>{selected.duration || '计算中'}</dd></div>
            <div><dt>{selected.metrics.primaryLabel}</dt><dd>{metricText(selected)}</dd></div>
          </dl>
          <Progress
            className="training-detail-hero-progress"
            percent={Math.max(0, Math.min(100, Math.round(selected.progress)))}
            status={selected.status === 'failed' ? 'exception' : selected.status === 'completed' ? 'success' : isActiveRun(selected) ? 'active' : 'normal'}
            strokeColor={selected.status === 'interrupted' || selected.status === 'cancelled' ? '#9aa7a2' : undefined}
            showInfo={false}
          />
        </section>
        <section className="training-detail-note" aria-label="训练备注">
          <div className="training-detail-note-head">
            <strong>备注</strong>
            <Button size="small" type="text" icon={<Pencil size={13} />} onClick={() => openNoteEditor(selected)}>{selected.note ? '编辑' : '添加备注'}</Button>
          </div>
          <p className={selected.note ? undefined : 'empty'}>{selected.note || '还没有备注。写下结论，例如「测试 mAP50-95 0.4956，当前最好的一版」。'}</p>
        </section>
        {detailsLoading && !selectedDetails ? <div className="training-detail-loading"><Spin /></div> : selectedDetails ? <Tabs defaultActiveKey="overview" items={[
          { key: 'overview', label: '概览', children: <TrainingOverviewTab run={selected} details={selectedDetails} recoveryPending={recoveryPending} onResume={() => void recoverRun('resume')} onSafeRetry={() => void recoverRun('safe')} onEvaluateBest={() => void recoverRun('evaluation')} /> },
          { key: 'charts', label: '指标曲线', children: <TrainingChartsTab details={selectedDetails} /> },
          { key: 'results', label: `结果图像 (${selectedDetails.artifacts.filter((item) => item.kind === 'image').length})`, children: <TrainingResultsTab details={selectedDetails} /> },
          { key: 'logs', label: '运行日志', children: <TrainingLogsTab details={selectedDetails} /> },
          { key: 'artifacts', label: `权重与文件 (${selectedDetails.artifacts.length})`, children: <TrainingArtifactsTab details={selectedDetails} /> },
        ]} /> : <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="未能加载这次运行的详情，可以关闭后重试。" />}
        {isMobile && selected.status === 'completed' && <div className="training-detail-mobile-bar">
          <Button type="primary" block icon={<Box size={15} />} onClick={() => void openRegisterModel(selected)}>注册候选模型</Button>
        </div>}
      </div>}
    </Drawer>
    <Modal title="修改备注" open={noteEditorOpen} onCancel={() => setNoteEditorOpen(false)} onOk={() => void saveNote()} okText="保存" confirmLoading={noteSaving} destroyOnHidden>
      <Input.TextArea
        rows={4}
        maxLength={2000}
        showCount
        value={noteDraft}
        onChange={(event) => setNoteDraft(event.target.value)}
        placeholder="例如：测试 mAP50-95 0.4956，是目前最好的一版，已导出为正式权重"
      />
      <p className="training-note-hint">备注只影响显示和搜索，不改动训练结果；清空后保存即删除备注。</p>
    </Modal>
    <Modal title="注册候选模型" open={Boolean(registerRun)} onCancel={() => setRegisterRun(undefined)} onOk={() => void registerModel()} okText="注册">
      <Form form={modelForm} layout="vertical">
        <Form.Item name="name" label="模型名称" rules={[{ required: true }]}><Input /></Form.Item>
        <Form.Item name="version" label="语义版本" rules={[{ required: true, pattern: /^\d+\.\d+\.\d+$/, message: '请输入例如 1.0.0 的语义版本' }]}><Input /></Form.Item>
      </Form>
    </Modal>
  </div>
}
