import { formatBeijingDateTime } from '../../time'
import { useEffect, useMemo, useReducer, useRef, useState } from 'react'
import { Alert, Button, Drawer, Empty, Input, InputNumber, List, Modal, Pagination, Progress, Segmented, Select, Slider, Space, Tag, Tooltip, message } from 'antd'
import { ArrowLeft, Box, ChevronLeft, ChevronRight, MousePointer2, Pentagon, Redo2, RefreshCw, RotateCcw, ScanEye, ScanSearch, ShieldCheck, Sparkles, Undo2, Upload } from 'lucide-react'

import { api, type AiConnection, type AiFrameReviewApiResponse, type AnnotationImageApiResponse, type AnnotationImageSummaryApiResponse, type AnnotationQualityIssueApiResponse, type AnnotationQualityReportApiResponse, type AnnotationShapeApiResponse, type AnnotationStatus, type AnnotationTool, type DatasetReleaseSummary, type LabelModelApiResponse, type SamModel, type TaskClassExample, type TaskSummary } from '../../api'
import AnnotationCanvas from './AnnotationCanvas'
import AnnotationImageEnhancementControl from './AnnotationImageEnhancementControl'
import { AnnotationInspector } from './AnnotationInspector'
import { AnnotationOnboardingTour, shouldShowAnnotationTour } from './AnnotationOnboardingTour'
import { useAuth } from '../../auth/AuthContext'
import { ClassExampleFromAnnotationModal } from './ClassExampleFromAnnotationModal'
import { AnnotationQualityPanel } from './AnnotationQualityPanel'
import { ClassExamplePin, ClassExamplesDrawer, ClassExampleTrigger, ClassExamplesEntryButton, type ClassExampleGuideContext } from './ClassExampleGuide'
import { groupExamplesByClass } from '../tasks/classExamplePresentation'
import { useMobileViewport } from '../../responsive/useMobileViewport'
import { isPointInsidePolygon } from './annotationGeometry'
import {
  ANNOTATION_IMAGE_ENHANCEMENT_PRESETS,
  DEFAULT_ANNOTATION_IMAGE_ENHANCEMENT,
  normalizeAnnotationImageEnhancement,
  resolveAnnotationImageEnhancement,
  type AnnotationImageEnhancement,
  type AnnotationImageEnhancementPreset,
} from './annotationImageEnhancement'
import { taskOptionLabel } from '../../taskPresentation'
import { resolveAnnotationTaskId } from './classLabels'
import { createAnnotationInteraction, reduceAnnotationInteraction } from './annotationInteraction'
import { annotationToolHint, buildObjectPresentation, classColor, findCreatedShapeId } from './annotationPresentation'
import {
  findingKindLabel,
  initialReviewLevel,
  initialReviewModel,
  reasoningLevelOptions,
  reviewCostLine,
  reviewModelOptions,
  reviewVerdictPresentation,
} from './aiReviewPresentation'
import { annotationStatusLabels, imageContextMeta, imageContextTitle, queueItemLabel, queueItemMeta, queueItemNumber } from './annotationQueuePresentation'
import { createNativeExportName, nextDatasetVersion } from './publicationDefaults'
import { previewSplitCounts, validateSplitRatios, type SplitRatios } from './splitRatios'
import { resolveAnnotationQueuePage } from './annotationPagination'
import { createAnnotationHandoffSync, parseAnnotationHandoff, trainingHandoffSearch, type WorkflowNavigate } from '../../workflowHandoff'

const statusLabels = annotationStatusLabels

type StatusFilter = AnnotationStatus | undefined

export default function AnnotationPage({ tasks, onNavigate, refreshDashboard }: { tasks: TaskSummary[]; onNavigate: WorkflowNavigate; refreshDashboard: () => void }) {
  const isMobile = useMobileViewport()
  const { user } = useAuth()
  const tourUserKey = user?.id || user?.username || 'local'
  const [tourState, setTourState] = useState(() => ({ userKey: tourUserKey, open: shouldShowAnnotationTour(tourUserKey) }))
  const tourOpen = tourState.userKey === tourUserKey ? tourState.open : shouldShowAnnotationTour(tourUserKey)
  const setTourOpen = (open: boolean) => setTourState({ userKey: tourUserKey, open })
  useEffect(() => {
    setTourState({ userKey: tourUserKey, open: shouldShowAnnotationTour(tourUserKey) })
  }, [tourUserKey])
  const [classExamples, setClassExamples] = useState<TaskClassExample[]>([])
  const [examplesOpen, setExamplesOpen] = useState(false)
  const [setExampleOpen, setSetExampleOpen] = useState(false)
  const [pinnedClassKey, setPinnedClassKey] = useState<string>()
  const [handoff] = useState(() => parseAnnotationHandoff(window.location.search))
  const pendingFrameRef = useRef(handoff.frameId)
  const [taskId, setTaskId] = useState<string | undefined>(handoff.taskId)
  const activeTaskRef = useRef(taskId)
  activeTaskRef.current = taskId
  const [status, setStatus] = useState<StatusFilter>(handoff.autoSync ? 'pending' : undefined)
  const [autoSyncPending, setAutoSyncPending] = useState(handoff.autoSync)
  const [autoSyncError, setAutoSyncError] = useState('')
  const [synchronizeHandoff] = useState(() => createAnnotationHandoffSync(handoff.taskId ?? '', api.syncAnnotationImages))
  const [images, setImages] = useState<AnnotationImageSummaryApiResponse[]>([])
  const [current, setCurrent] = useState<AnnotationImageApiResponse>()
  const [page, setPage] = useState(1)
  const [pageSize] = useState(30)
  const [total, setTotal] = useState(0)
  const [statusCounts, setStatusCounts] = useState<Record<AnnotationStatus, number>>({ pending: 0, annotated: 0, reviewed: 0 })
  const [queueLoading, setQueueLoading] = useState(false)
  const queueRequestId = useRef(0)
  const detailRequestId = useRef(0)
  const [interaction, dispatchInteraction] = useReducer(reduceAnnotationInteraction, 0, createAnnotationInteraction)
  const [samModel, setSamModel] = useState<SamModel>('sam2_t.pt')
  const [samPendingPoint, setSamPendingPoint] = useState<[number, number]>()
  const [samPrompts, setSamPrompts] = useState<Array<{ point: [number, number]; label: 0 | 1 }>>([])
  const [samRedo, setSamRedo] = useState<Array<{ point: [number, number]; label: 0 | 1 }>>([])
  const [samPreview, setSamPreview] = useState<number[]>([])
  const [samPreviewMode, setSamPreviewMode] = useState<'polygon' | 'pixels'>('polygon')
  const [samSimplify, setSamSimplify] = useState(0.2)
  const warmedSamModels = useRef(new Set<string>())
  const warmedDetectModels = useRef(new Set<string>())
  const [labelModels, setLabelModels] = useState<LabelModelApiResponse[]>([])
  const [detectOpen, setDetectOpen] = useState(false)
  const [detectModel, setDetectModel] = useState<string>()
  const [detectConfidence, setDetectConfidence] = useState(0.25)
  const [detectIou, setDetectIou] = useState(0.7)
  const [busy, setBusy] = useState(false)
  const [exportOpen, setExportOpen] = useState(false)
  const [exportName, setExportName] = useState('native-reviewed')
  const [datasetDisplayName, setDatasetDisplayName] = useState('')
  const [datasetVersion, setDatasetVersion] = useState('0.1.0')
  const [reviewedCount, setReviewedCount] = useState(0)
  const [splitRatios, setSplitRatios] = useState<SplitRatios>({ train: 70, val: 20, test: 10 })
  const [splitMode, setSplitMode] = useState<'baseline' | 'incremental_train_only'>('baseline')
  const [baseReleases, setBaseReleases] = useState<DatasetReleaseSummary[]>([])
  const [baseReleaseId, setBaseReleaseId] = useState<string>()
  const [imageEnhancementPreset, setImageEnhancementPreset] = useState<AnnotationImageEnhancementPreset>('original')
  const [imageEnhancement, setImageEnhancement] = useState<AnnotationImageEnhancement>({ ...DEFAULT_ANNOTATION_IMAGE_ENHANCEMENT })
  const [previewOriginalImage, setPreviewOriginalImage] = useState(false)
  const [hintVisible, setHintVisible] = useState(true)
  const [qualityOpen, setQualityOpen] = useState(false)
  const [qualityReport, setQualityReport] = useState<AnnotationQualityReportApiResponse>()
  const [qualityLoading, setQualityLoading] = useState(false)
  const [qualityError, setQualityError] = useState('')
  const qualityRequestId = useRef(0)
  const focusShapeRef = useRef<string | undefined>(undefined)
  const [aiReviewOpen, setAiReviewOpen] = useState(false)
  const [aiConnections, setAiConnections] = useState<AiConnection[]>([])
  const [aiConnectionsLoading, setAiConnectionsLoading] = useState(false)
  const [reviewConnectionId, setReviewConnectionId] = useState<string>()
  const [reviewModel, setReviewModel] = useState<string>()
  const [reviewLevel, setReviewLevel] = useState('')
  const [reviewRunning, setReviewRunning] = useState(false)
  const [review, setReview] = useState<AiFrameReviewApiResponse | null>(null)
  const [reviewError, setReviewError] = useState('')

  const load = async (targetPage = page, preferredFrameId?: string, preferredDetail?: AnnotationImageApiResponse) => {
    if (!taskId) {
      setImages([]); setCurrent(undefined); setTotal(0)
      return
    }
    const requestId = ++queueRequestId.current
    setQueueLoading(true)
    try {
      const next = await api.listAnnotationImages(taskId, status, targetPage, pageSize)
      if (requestId !== queueRequestId.current) return
      setImages(next.items)
      setTotal(next.total)
      setStatusCounts(next.status_counts)
      const maximumPage = Math.max(1, Math.ceil(next.total / pageSize))
      if (targetPage > maximumPage) {
        setCurrent(undefined)
        setPage(maximumPage)
        return
      }
      if (preferredDetail && preferredDetail.frame_id === preferredFrameId) {
        setCurrent(preferredDetail)
        return
      }
      // A handoff frame (evaluation error -> annotation) may sit on another
      // page of the queue; open it anyway instead of silently selecting the
      // first image of page 1.
      const selectedFrameId = preferredFrameId || next.items[0]?.frame_id
      if (!selectedFrameId) {
        setCurrent(undefined)
        return
      }
      let detail
      try {
        detail = await api.getAnnotationImage(selectedFrameId)
      } catch (reason) {
        // The frame can be gone between the evaluation and the click
        // (cleanup or storage rebuild). Fall back to the queue instead of
        // leaving an empty canvas.
        const fallback = next.items[0]?.frame_id
        if (!preferredFrameId || !fallback) throw reason
        detail = await api.getAnnotationImage(fallback)
        message.warning('目标帧已不在标注队列，已显示当前队列第一张')
      }
      if (requestId === queueRequestId.current) setCurrent(detail)
    } finally {
      if (requestId === queueRequestId.current) setQueueLoading(false)
      // The newest load that tried the handoff frame owns the ref from now on;
      // later filter/page loads should fall back to normal queue selection.
      if (preferredFrameId && requestId === queueRequestId.current) pendingFrameRef.current = undefined
    }
  }

  useEffect(() => {
    if (!taskId && tasks.length) setTaskId(tasks[0].id)
  }, [taskId, tasks])
  useEffect(() => {
    setPinnedClassKey(undefined)
    setExamplesOpen(false)
    if (!taskId) { setClassExamples([]); return }
    let active = true
    void api.listTaskClassExamples(taskId)
      .then((examples) => { if (active) setClassExamples(examples) })
      .catch(() => { if (active) setClassExamples([]) })
    return () => { active = false }
  }, [taskId])
  useEffect(() => {
    if (!taskId) { setLabelModels([]); return }
    let active = true
    void api.listLabelModels(taskId)
      .then((models) => { if (active) setLabelModels(models) })
      .catch(() => { if (active) setLabelModels([]) })
    return () => { active = false }
  }, [taskId])
  useEffect(() => {
    if (!autoSyncPending || !taskId || taskId !== handoff.taskId) return
    if (!tasks.some((task) => task.id === taskId)) {
      setAutoSyncError('指定业务任务不存在，请重新选择任务。')
      return
    }
    let active = true
    setBusy(true)
    void synchronizeHandoff().then((result) => {
      if (!active) return
      setAutoSyncError('')
      setAutoSyncPending(false)
      const url = new URL(window.location.href)
      url.searchParams.delete('sync')
      window.history.replaceState(window.history.state, '', url.pathname + url.search)
      message.success('已同步 ' + result.synced_count + ' 张新图片，已打开待标注队列')
    }).catch((reason) => {
      if (active) setAutoSyncError(reason instanceof Error ? reason.message : '自动同步失败')
    }).finally(() => {
      if (active) setBusy(false)
    })
    return () => { active = false }
  }, [taskId, autoSyncPending, synchronizeHandoff, tasks, handoff.taskId])
  useEffect(() => {
    if (autoSyncPending) return
    // Keep the handoff frame until a load actually opens it: under
    // StrictMode the effect runs twice, and clearing it up front made the
    // second run select the first image of the queue instead of the target.
    void load(page, pendingFrameRef.current).catch((reason) => message.error(reason.message))
  }, [taskId, status, page, autoSyncPending])
  useEffect(() => {
    dispatchInteraction({ type: 'image-change', classCount: current?.classes.length ?? 0, readonly: current?.status === 'reviewed' })
    clearSmartSelect()
    const focusShapeId = focusShapeRef.current
    focusShapeRef.current = undefined
    if (focusShapeId && current?.shapes.some((shape) => shape.id === focusShapeId)) {
      dispatchInteraction({ type: 'select-shape', shapeId: focusShapeId })
    }
  }, [current?.frame_id, current?.status, current?.classes.length])

  const selectImage = async (frameId: string) => {
    const requestId = ++detailRequestId.current
    dispatchInteraction({ type: 'image-change', classCount: 0 })
    clearSmartSelect()
    try {
      const detail = await api.getAnnotationImage(frameId)
      if (requestId === detailRequestId.current) setCurrent(detail)
    } catch (reason) {
      message.error(reason instanceof Error ? reason.message : '读取标注详情失败')
    }
  }

  const moveBy = (direction: 1 | -1) => {
    if (!images.length) return
    const index = images.findIndex((item) => item.frame_id === current?.frame_id)
    const target = index >= 0
      ? images[index + direction]
      : direction > 0 ? images[0] : images[images.length - 1]
    if (target) { void selectImage(target.frame_id); return }
    const maximumPage = Math.max(1, Math.ceil(total / pageSize))
    if (direction > 0 && page < maximumPage) setPage(page + 1)
    else if (direction < 0 && page > 1) setPage(page - 1)
  }

  const applyServerImage = (next: AnnotationImageApiResponse) => {
    setCurrent(next)
    setImages((items) => items.map((item) => item.frame_id === next.frame_id ? {
      ...item,
      status: next.status,
      revision: next.revision,
      shape_count: next.shapes.length,
      updated_at: next.updated_at,
    } : item))
  }

  const selectedShape = current?.shapes.find((shape) => shape.id === interaction.selectedShapeId)
  const displayNames = useMemo(() => tasks.find((task) => task.id === current?.task_id)?.class_display_names ?? {}, [current?.task_id, tasks])
  const objects = useMemo(() => buildObjectPresentation(current?.shapes ?? [], displayNames), [current?.shapes, displayNames])

  const mutate = async (operation: () => Promise<AnnotationImageApiResponse>) => {
    try {
      setBusy(true)
      const next = await operation()
      const itemStillMatches = !status || next.status === status
      const nextPage = resolveAnnotationQueuePage({ reason: 'item-updated', page, pageSize, total, itemStillMatches })
      if (nextPage !== page) {
        setCurrent(undefined)
        setPage(nextPage)
      } else {
        await load(page, next.frame_id, next)
      }
      return next
    } catch (reason) {
      const detail = reason instanceof Error ? reason.message : '标注操作失败'
      if (/revision|conflict|409/i.test(detail)) {
        message.warning('标注已被其他操作更新，请确认最新对象后重试。')
      } else {
        message.error(detail)
      }
      if (current) applyServerImage(await api.getAnnotationImage(current.frame_id))
      return undefined
    } finally {
      setBusy(false)
    }
  }

  const createShape = async (shapeType: 'box' | 'polygon', coordinates: number[]) => {
    if (!current) return
    const beforeIds = current.shapes.map((shape) => shape.id)
    const classId = interaction.newClassId
    const className = current.classes[classId]
    if (classId < 0 || !className) return message.warning('请先选择新建对象类别')
    const next = await mutate(() => api.createAnnotationShape(current.frame_id, { revision: current.revision, class_id: classId, class_name: className, shape_type: shapeType, coordinates, source: 'manual' }))
    const createdId = next && findCreatedShapeId(beforeIds, next.shapes.map((shape) => shape.id))
    if (createdId) dispatchInteraction({ type: 'select-shape', shapeId: createdId })
  }

  const updateShape = (shape: AnnotationShapeApiResponse, coordinates: number[]) => {
    if (!current) return
    void mutate(() => api.updateAnnotationShape(current.frame_id, shape.id, { revision: current.revision, class_id: shape.class_id, class_name: shape.class_name, shape_type: shape.shape_type, coordinates, source: shape.source }))
  }

  const saveSelectedShapeClass = async () => {
    if (!current || !selectedShape || interaction.classDraft === undefined) return
    const nextClassId = interaction.classDraft
    const next = await mutate(() => api.updateAnnotationShape(current.frame_id, selectedShape.id, { revision: current.revision, class_id: nextClassId, class_name: current.classes[nextClassId], shape_type: selectedShape.shape_type, coordinates: selectedShape.coordinates, source: selectedShape.source }))
    if (next?.shapes.some((shape) => shape.id === selectedShape.id)) dispatchInteraction({ type: 'cancel-class-edit' })
  }

  const deleteSelected = () => {
    if (!current || !selectedShape) return
    const object = objects.find((item) => item.id === selectedShape.id)
    Modal.confirm({
      title: `删除对象 #${object?.number ?? '?'}？`,
      content: `将删除“${object?.label ?? selectedShape.class_name}”。此操作无法撤销。`,
      okText: '删除对象',
      okButtonProps: { danger: true },
      cancelText: '取消',
      onOk: async () => {
        const next = await mutate(() => api.deleteAnnotationShape(current.frame_id, selectedShape.id, current.revision))
        if (next) dispatchInteraction({ type: 'select-shape', shapeId: undefined })
      },
    })
  }

  const applyStatus = (nextStatus: AnnotationStatus) => {
    if (!current) return
    if (nextStatus === 'reviewed' && current.shapes.length === 0) {
      Modal.confirm({
        title: '确认这张图没有任务目标？',
        content: '审核后这张图会作为负样本保留，导出数据集时生成空标签。请确认画面中确实不存在需要标注的目标。',
        okText: '确认无目标并审核',
        cancelText: '继续检查',
        onOk: () => mutateStatus(nextStatus),
      })
      return
    }
    void mutateStatus(nextStatus)
  }

  const mutateStatus = async (nextStatus: AnnotationStatus) => {
    const next = await mutate(() => api.setAnnotationStatus(current!.frame_id, current!.revision, nextStatus))
    if (next) message.success(nextStatus === 'reviewed' ? '已审核，停留在这张图' : nextStatus === 'pending' ? '已退回待标注' : '已退回修改')
    return next
  }

  const draftCount = current?.shapes.filter((shape) => shape.status === 'draft').length ?? 0

  const openDetect = () => {
    if (!labelModels.length) return message.warning('当前任务没有可用的已发布模型，请先在模型页发布同类型模型')
    setDetectModel(labelModels[0]?.model_source)
    setDetectOpen(true)
  }

  const runModelDetect = async () => {
    if (!current || !detectModel) return
    const messageKey = 'model-prelabel'
    try {
      setBusy(true)
      message.loading({ key: messageKey, content: warmedDetectModels.current.has(detectModel) ? '模型检测中…' : '模型检测中，首次加载模型可能需要 5–20 秒…', duration: 0 })
      const result = await api.detectAnnotationObjects(current.frame_id, { revision: current.revision, model_source: detectModel, confidence: detectConfidence, iou: detectIou })
      warmedDetectModels.current.add(detectModel)
      setDetectOpen(false)
      await load(page, current.frame_id, result.image)
      if (result.created === 0) {
        message.warning({
          key: messageKey,
          content: result.unmapped_classes.length
            ? `模型输出的类别无法映射到任务类别：${result.unmapped_classes.join('、')}`
            : '当前图片没有检测到目标，可调低置信度阈值重试',
          duration: 6,
        })
      } else {
        message.success({
          key: messageKey,
          content: `新增 ${result.created} 个模型草稿；逐个检查后采纳，或点击“采纳全部草稿”`,
          duration: 5,
        })
      }
    } catch (reason) {
      message.error({ key: messageKey, content: reason instanceof Error ? reason.message : '模型检测失败', duration: 6 })
    } finally {
      setBusy(false)
    }
  }

  const setShapeStatus = (shapeId: string, nextStatus: 'confirmed' | 'rejected') => {
    if (!current) return
    void mutate(() => api.setAnnotationShapeStatus(current.frame_id, shapeId, current.revision, nextStatus))
  }

  const confirmAllDrafts = () => {
    if (!current || !draftCount) return
    Modal.confirm({
      title: `采纳全部 ${draftCount} 个模型草稿？`,
      content: '采纳后这些对象会成为正式标注，导出数据集时会被包含。建议先逐个检查明显误检。',
      okText: '全部采纳',
      cancelText: '继续检查',
      onOk: () => mutate(() => api.confirmAllAnnotationDrafts(current.frame_id, current.revision)),
    })
  }

  const clearSmartSelect = () => {
    setSamPrompts([]); setSamRedo([]); setSamPreview([]); setSamPendingPoint(undefined)
  }

  const changeTool = (tool: AnnotationTool) => {
    clearSmartSelect()
    dispatchInteraction({ type: 'tool', tool })
  }

  const runSamPreview = async (prompts: Array<{ point: [number, number]; label: 0 | 1 }>, simplify = samSimplify) => {
    if (!current) return
    const messageKey = 'sam2-segmentation'
    try {
      setBusy(true)
      setSamPendingPoint(prompts[prompts.length - 1]?.point)
      message.loading({ key: messageKey, content: warmedSamModels.current.has(samModel) ? 'SAM2 正在更新分割结果…' : 'SAM2 正在加载模型并分割，首次可能需要 15–30 秒…', duration: 0 })
      const result = await api.previewAnnotationWithSam(current.frame_id, { model: samModel, positive_points: prompts.filter((item) => item.label === 1).map((item) => item.point), negative_points: prompts.filter((item) => item.label === 0).map((item) => item.point), simplify })
      warmedSamModels.current.add(samModel)
      setSamPreview(result.polygon)
      message.success({ key: messageKey, content: result.model_was_loaded ? 'SAM2 模型已加载，后续点选将直接复用' : 'SAM2 预览已更新，确认后点击保存对象', duration: 2 })
    } catch (reason) {
      message.error({ key: messageKey, content: reason instanceof Error ? reason.message : 'SAM2 分割失败', duration: 5 })
    } finally {
      setSamPendingPoint(undefined)
      setBusy(false)
    }
  }

  const samPoint = (point: [number, number]) => {
    const label: 0 | 1 = samPreview.length >= 6 && isPointInsidePolygon(point, samPreview) ? 0 : 1
    const next = [...samPrompts, { point, label }]
    setSamPrompts(next)
    setSamRedo([])
    void runSamPreview(next)
  }

  const undoSam = () => {
    if (!samPrompts.length || busy) return
    const removed = samPrompts[samPrompts.length - 1]
    const next = samPrompts.slice(0, -1)
    setSamPrompts(next); setSamRedo((items) => [removed, ...items])
    if (next.some((item) => item.label === 1)) void runSamPreview(next); else setSamPreview([])
  }

  const redoSam = () => {
    if (!samRedo.length || busy) return
    const restored = samRedo[0]
    const next = [...samPrompts, restored]
    setSamPrompts(next); setSamRedo((items) => items.slice(1)); void runSamPreview(next)
  }

  const finishSam = async () => {
    if (!current || samPreview.length < 6 || busy) return
    const classId = interaction.newClassId
    const className = current.classes[classId]
    if (classId < 0 || !className) return message.warning('请先选择新建对象类别')
    try {
      setBusy(true)
      const beforeIds = current.shapes.map((shape) => shape.id)
      const next = await api.createAnnotationShape(current.frame_id, { revision: current.revision, class_id: classId, class_name: className, shape_type: 'polygon', coordinates: samPreview, source: 'sam2' })
      await load(page, next.frame_id, next)
      const createdId = findCreatedShapeId(beforeIds, next.shapes.map((shape) => shape.id))
      clearSmartSelect()
      dispatchInteraction({ type: 'select-shape', shapeId: createdId })
      message.success('智能分割已保存，可在选择模式下拖动顶点继续修正')
    } catch (reason) { message.error(reason instanceof Error ? reason.message : '保存智能分割失败') } finally { setBusy(false) }
  }

  useEffect(() => {
    const keyboard = (event: KeyboardEvent) => {
      const target = event.target
      if (target instanceof HTMLElement && (target.matches('input, textarea, [contenteditable="true"]') || target.closest('.ant-select, .ant-input-number'))) return
      if (event.key === 'Enter') {
        if (interaction.classDraft !== undefined) void saveSelectedShapeClass()
        else if (interaction.tool === 'sam') void finishSam()
        return
      }
      if (event.key === 'Escape') {
        if (interaction.classDraft !== undefined) {
          dispatchInteraction({ type: 'escape' })
        } else if (interaction.tool === 'sam' && (samPrompts.length || samPreview.length)) {
          clearSmartSelect()
        } else {
          dispatchInteraction({ type: 'escape' })
        }
        return
      }
      if (event.metaKey || event.ctrlKey || event.altKey) return
      if (event.key === '?') {
        if (classExamples.length) {
          event.preventDefault()
          setExamplesOpen((value) => !value)
        }
        return
      }
      if (event.key === 'ArrowLeft') { event.preventDefault(); moveBy(-1); return }
      if (event.key === 'ArrowRight') { event.preventDefault(); moveBy(1); return }
      if ((event.key === 'Delete' || event.key === 'Backspace') && interaction.selectedShapeId && !interaction.readonly) {
        event.preventDefault(); deleteSelected(); return
      }
      if (!current || current.status === 'reviewed') return
      if (event.key.toLowerCase() === 'v') changeTool('select')
      else if (event.key.toLowerCase() === 'b' && current.task_type === 'detect') changeTool('box')
      else if (event.key.toLowerCase() === 'p' && current.task_type === 'segment') changeTool('polygon')
      else if (event.key.toLowerCase() === 's' && current.task_type === 'segment') changeTool('sam')
      else if (/^[1-9]$/.test(event.key)) {
        const classId = Number(event.key) - 1
        if (classId < current.classes.length) dispatchInteraction({ type: 'set-new-class', classId })
      }
    }
    window.addEventListener('keydown', keyboard)
    return () => window.removeEventListener('keydown', keyboard)
  }, [interaction, current, selectedShape, samPreview, samPrompts, busy, images, page, total, classExamples.length])

  const sync = async () => {
    if (!taskId) return message.warning('请先选择任务')
    try {
      setBusy(true)
      const result = await (autoSyncPending && taskId === handoff.taskId
        ? synchronizeHandoff()
        : api.syncAnnotationImages(taskId))
      setAutoSyncError('')
      setAutoSyncPending(false)
      const url = new URL(window.location.href)
      url.searchParams.delete('sync')
      window.history.replaceState(window.history.state, '', url.pathname + url.search)
      setCurrent(undefined)
      if (page !== 1) setPage(1); else if (!autoSyncPending) await load(1)
      message.success(`已同步 ${result.synced_count} 张新图片，队列共 ${result.total_count} 张`)
    } catch (reason) { message.error(reason instanceof Error ? reason.message : '同步失败') } finally { setBusy(false) }
  }

  const loadQuality = async () => {
    const qualityTaskId = resolveAnnotationTaskId(taskId, current?.task_id)
    if (!qualityTaskId) {
      setQualityReport(undefined)
      setQualityError('请先选择任务')
      return
    }
    const requestId = ++qualityRequestId.current
    setQualityLoading(true)
    setQualityError('')
    try {
      const report = await api.getAnnotationQuality(qualityTaskId)
      if (requestId === qualityRequestId.current) setQualityReport(report)
    } catch (reason) {
      if (requestId === qualityRequestId.current) setQualityError(reason instanceof Error ? reason.message : '质检失败')
    } finally {
      if (requestId === qualityRequestId.current) setQualityLoading(false)
    }
  }

  const openQuality = () => {
    setQualityOpen(true)
    setQualityReport(undefined)
    void loadQuality()
  }

  const focusQualityIssue = async (issue: AnnotationQualityIssueApiResponse) => {
    setQualityOpen(false)
    if (current?.frame_id === issue.frame_id) {
      dispatchInteraction({ type: 'image-change', classCount: current.classes.length, readonly: current.status === 'reviewed' })
      clearSmartSelect()
      if (issue.shape_id && current.shapes.some((shape) => shape.id === issue.shape_id)) {
        dispatchInteraction({ type: 'select-shape', shapeId: issue.shape_id })
      }
      return
    }
    const requestId = ++detailRequestId.current
    focusShapeRef.current = issue.shape_id ?? undefined
    try {
      const detail = await api.getAnnotationImage(issue.frame_id)
      if (requestId === detailRequestId.current) setCurrent(detail)
    } catch (reason) {
      focusShapeRef.current = undefined
      message.error(reason instanceof Error ? reason.message : '定位图片失败')
    }
  }

  const loadFrameReview = async (frameId: string) => {
    setAiConnectionsLoading(true)
    setReviewError('')
    try {
      const [connections, latest] = await Promise.all([
        api.listAiConnections(),
        api.getLatestFrameReview(frameId),
      ])
      setAiConnections(connections)
      setReview(latest)
      const currentConnection = connections.find((item) => item.id === reviewConnectionId && item.enabled)
      const pick = currentConnection ?? connections.find((item) => item.enabled && (item.default_model || item.models.length))
      if (!currentConnection) {
        setReviewConnectionId(pick?.id)
        const model = initialReviewModel(pick)
        setReviewModel(model)
        setReviewLevel(initialReviewLevel(pick?.models.find((item) => item.id === model)))
      }
    } catch (reason) {
      setReviewError(reason instanceof Error ? reason.message : '读取 AI 接入点失败')
    } finally {
      setAiConnectionsLoading(false)
    }
  }

  const openAiReview = () => {
    if (!current) return
    setAiReviewOpen(true)
    setReview(null)
    void loadFrameReview(current.frame_id)
  }

  const changeReviewConnection = (connectionId: string) => {
    setReviewConnectionId(connectionId)
    const connection = aiConnections.find((item) => item.id === connectionId)
    const model = initialReviewModel(connection)
    setReviewModel(model)
    setReviewLevel(initialReviewLevel(connection?.models.find((item) => item.id === model)))
    setReviewError('')
  }

  const changeReviewModel = (modelId: string) => {
    setReviewModel(modelId)
    const connection = aiConnections.find((item) => item.id === reviewConnectionId)
    setReviewLevel(initialReviewLevel(connection?.models.find((item) => item.id === modelId)))
  }

  const runAiReview = async () => {
    if (!current || !reviewConnectionId || !reviewModel) return
    setReviewRunning(true)
    setReviewError('')
    try {
      const result = await api.reviewAnnotationFrame(current.frame_id, {
        connection_id: reviewConnectionId,
        model: reviewModel,
        level: reviewLevel || null,
      })
      setReview(result)
    } catch (reason) {
      setReviewError(reason instanceof Error ? reason.message : 'AI 复核失败')
    } finally {
      setReviewRunning(false)
    }
  }

  const focusReviewFinding = (shapeId: string) => {
    if (!current?.shapes.some((shape) => shape.id === shapeId)) return
    setAiReviewOpen(false)
    dispatchInteraction({ type: 'select-shape', shapeId })
  }

  const exportReviewed = async () => {
    const exportTaskId = resolveAnnotationTaskId(taskId, current?.task_id)
    if (!exportTaskId) {
      message.warning('请先选择要导出的任务')
      return
    }
    try {
      setBusy(true)
      const result = await api.exportNativeAnnotations(exportTaskId, exportName)
      const release = await api.releaseDataset(
        exportTaskId,
        result.export_id,
        datasetDisplayName.trim(),
        datasetVersion,
        splitRatios,
        42,
        splitMode,
        splitMode === 'incremental_train_only' ? baseReleaseId ?? null : null,
      )
      setExportOpen(false)
      refreshDashboard()
      const skipped = result.duplicate_samples_skipped ?? 0
      Modal.success({
        title: `数据集 v${datasetVersion} 已发布`,
        content: [
          result.sample_count === 1 ? '已导出 1 张审核图片。这是单图流程测试，验证集会复用训练图，评估指标不具备参考价值。' : `已导出 ${result.sample_count} 张审核图片，可以开始训练。`,
          skipped ? `另有 ${skipped} 张图片与已导出图片像素完全相同（重复上传），为防训练/验证/测试互相泄漏已自动跳过。` : '',
        ].filter(Boolean).join('\n'),
        okText: '创建训练',
        onOk: () => onNavigate('training', { search: trainingHandoffSearch(release.release_id) }),
      })
    } catch (reason) {
      const text = reason instanceof Error ? reason.message : '导出或发布失败'
      if (text.includes('already exists') && text.includes('annotation-')) {
        const fresh = createNativeExportName()
        setExportName(fresh)
        message.error(`导出名称已被占用，已换成 ${fresh}，请再点一次「导出并发布」`)
      } else {
        message.error(text)
      }
    } finally { setBusy(false) }
  }

  const openExport = async () => {
    const exportTaskId = resolveAnnotationTaskId(taskId, current?.task_id)
    if (!exportTaskId) return message.warning('请先选择要导出的任务')
    setExportName(createNativeExportName())
    setDatasetDisplayName(`${exportTaskId} 数据集`)
    setExportOpen(true)
    try {
      setBusy(true)
      const [releases, reviewed] = await Promise.all([
        api.releases(),
        api.listAnnotationImages(exportTaskId, 'reviewed', 1, 1),
      ])
      const taskReleases = releases
        .filter((release) => release.task_id === exportTaskId && release.status === 'published')
        .sort((left, right) => right.version.localeCompare(left.version, undefined, { numeric: true }))
      setBaseReleases(taskReleases)
      setBaseReleaseId(taskReleases[0]?.id)
      setSplitMode(taskReleases.length ? 'incremental_train_only' : 'baseline')
      setDatasetVersion(nextDatasetVersion(releases, exportTaskId))
      setReviewedCount(reviewed.total)
    } catch (reason) {
      message.error(reason instanceof Error ? reason.message : '读取发布信息失败')
    } finally {
      setBusy(false)
    }
  }

  const changeImageEnhancementPreset = (preset: AnnotationImageEnhancementPreset) => {
    setImageEnhancementPreset(preset)
    if (preset !== 'custom') setImageEnhancement({ ...ANNOTATION_IMAGE_ENHANCEMENT_PRESETS[preset] })
  }

  const changeImageEnhancement = (value: AnnotationImageEnhancement) => {
    setImageEnhancementPreset('custom')
    setImageEnhancement(normalizeAnnotationImageEnhancement(value))
  }

  const resetImageEnhancement = () => {
    setPreviewOriginalImage(false)
    setImageEnhancementPreset('original')
    setImageEnhancement({ ...DEFAULT_ANNOTATION_IMAGE_ENHANCEMENT })
  }

  const changeTask = (value: string | undefined) => {
    setAutoSyncPending(false)
    setAutoSyncError('')
    const url = new URL(window.location.href)
    url.searchParams.delete('sync')
    if (value) url.searchParams.set('task_id', value); else url.searchParams.delete('task_id')
    window.history.replaceState(window.history.state, '', url.pathname + url.search)
    dispatchInteraction({ type: 'image-change', classCount: 0 })
    clearSmartSelect()
    setTaskId(value)
    setPage(resolveAnnotationQueuePage({ reason: 'filter-change', page, pageSize, total }))
    setCurrent(undefined)
    setQualityOpen(false)
    setQualityReport(undefined)
    setQualityError('')
  }

  const changeStatus = (value: StatusFilter) => {
    dispatchInteraction({ type: 'image-change', classCount: 0 })
    clearSmartSelect()
    setStatus(value)
    setPage(resolveAnnotationQueuePage({ reason: 'filter-change', page, pageSize, total }))
    setCurrent(undefined)
  }

  const allCount = statusCounts.pending + statusCounts.annotated + statusCounts.reviewed
  const reviewedCountForTask = statusCounts.reviewed
  const reviewPercent = allCount > 0 ? Math.round((reviewedCountForTask / allCount) * 100) : 0
  const activeTask = tasks.find((task) => task.id === (current?.task_id ?? taskId))
  const examplesByClass = useMemo(() => groupExamplesByClass(classExamples), [classExamples])
  const exampleContext: ClassExampleGuideContext = {
    classes: current?.classes ?? activeTask?.classes ?? [],
    examplesByClass,
    displayNames: activeTask?.class_display_names ?? displayNames,
    pinnedClassKey,
    onPin: setPinnedClassKey,
  }
  const maximumPage = Math.max(1, Math.ceil(total / pageSize))
  const reviewConnection = aiConnections.find((item) => item.id === reviewConnectionId)
  const reviewModelEntry = reviewConnection?.models.find((item) => item.id === reviewModel)
  const reviewLevelOptions = reasoningLevelOptions(reviewModelEntry)
  const reviewPresentation = reviewVerdictPresentation(review)
  const currentIndex = current ? images.findIndex((item) => item.frame_id === current.frame_id) : -1
  const positionLabel = current
    ? currentIndex >= 0 ? `第 ${(page - 1) * pageSize + currentIndex + 1} 张` : '已不在当前筛选中'
    : undefined
  const hint = current ? annotationToolHint({
    tool: interaction.tool,
    classLabel: current.classes[interaction.newClassId] ? (displayNames[current.classes[interaction.newClassId]] ?? current.classes[interaction.newClassId]) : '',
    readonly: interaction.readonly,
  }) : ''

  useEffect(() => {
    if (!current) return
    setHintVisible(true)
    const timer = window.setTimeout(() => setHintVisible(false), 6000)
    return () => window.clearTimeout(timer)
  }, [current?.frame_id, interaction.tool])

  return <div className="annotation-page">
    {tourOpen && <AnnotationOnboardingTour key={tourUserKey} userKey={tourUserKey} taskType={current?.task_type} onClose={() => setTourOpen(false)} />}
    <header className="annotation-header">
      <div className="annotation-header-top">
        <div className="annotation-heading">
          <div className="annotation-title-row">
            <Button type="text" size="small" icon={<ArrowLeft size={15} />} onClick={() => onNavigate('review')}>数据筛选</Button>
            <h1>原生标注</h1>
            {activeTask && <Tag>{activeTask.display_name}</Tag>}
          </div>
          <p>左边挑图片，中间画对象，右边改对象并审核。审核通过后，这张图才会进入导出的数据集。</p>
        </div>
        <div className="annotation-header-actions">
          <div className="annotation-progress">
            <span><b>{reviewedCountForTask}</b> / {allCount} 张已审核</span>
            <Progress percent={reviewPercent} showInfo={false} size="small" strokeColor="#17816b" />
          </div>
          <Button onClick={() => setTourOpen(true)}>新手引导</Button>
          <span data-tour="examples"><ClassExamplesEntryButton context={exampleContext} onClick={() => setExamplesOpen(true)} /></span>
          <Button icon={<RotateCcw size={15} />} onClick={() => void sync()} loading={busy}>同步新图片</Button>
          <Tooltip title="检查重复框、越界框、极小或超大目标、低置信草稿。只读，不会修改标注。">
            <Button icon={<ShieldCheck size={15} />} disabled={busy || !resolveAnnotationTaskId(taskId, current?.task_id)} onClick={openQuality}>
              质检{qualityReport && qualityReport.error_count + qualityReport.warning_count > 0 ? ` (${qualityReport.error_count + qualityReport.warning_count})` : ''}
            </Button>
          </Tooltip>
          <Button type="primary" icon={<Upload size={15} />} disabled={busy || autoSyncPending || !resolveAnnotationTaskId(taskId, current?.task_id)} onClick={() => void openExport()}>导出数据集</Button>
        </div>
      </div>
      <div className="annotation-context-row">
        <div className="annotation-task-select">
          <span>任务</span>
          <Select
            disabled={busy}
            allowClear
            placeholder="选择任务"
            value={taskId}
            onChange={changeTask}
            options={tasks.map((task) => ({ value: task.id, label: taskOptionLabel(task) }))}
          />
        </div>
        <div className="annotation-status-tabs" role="tablist" aria-label="按状态筛选">
          {([
            { value: undefined, label: '全部', count: allCount },
            { value: 'pending' as AnnotationStatus, label: statusLabels.pending, count: statusCounts.pending },
            { value: 'annotated' as AnnotationStatus, label: statusLabels.annotated, count: statusCounts.annotated },
            { value: 'reviewed' as AnnotationStatus, label: statusLabels.reviewed, count: statusCounts.reviewed },
          ]).map((item) => <button
            key={item.label}
            type="button"
            role="tab"
            aria-selected={status === item.value}
            className={status === item.value ? 'active' : ''}
            onClick={() => changeStatus(item.value)}
          >{item.label}<b>{item.count}</b></button>)}
        </div>
        <span className="annotation-queue-summary">当前筛选 {total} 张</span>
      </div>
    </header>

    {autoSyncError && <Alert type="error" showIcon message="同步标注队列失败" description={autoSyncError} action={<Button loading={busy} onClick={() => void sync()}>重试同步</Button>} />}
    {autoSyncPending && !autoSyncError && <Alert type="info" showIcon message="正在同步已保留图片，同步完成后将显示待标注队列。" />}

    <div className="annotation-workspace">
      <aside className="annotation-queue" data-tour="queue">
        <div className="annotation-pane-heading">
          <div><strong>标注队列</strong><span>{total} 张</span></div>
          <div className="annotation-queue-stepper">
            <Button size="small" type="text" icon={<ChevronLeft size={15} />} disabled={busy || page <= 1} onClick={() => setPage(page - 1)} aria-label="上一页" />
            <span>{page} / {maximumPage}</span>
            <Button size="small" type="text" icon={<ChevronRight size={15} />} disabled={busy || page >= maximumPage} onClick={() => setPage(page + 1)} aria-label="下一页" />
          </div>
        </div>
        <List
          loading={queueLoading}
          dataSource={images}
          locale={{ emptyText: <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description={taskId ? '这个筛选下没有图片；点右上角「同步新图片」把已筛选的图拉过来。' : '先选择一个任务'} /> }}
          renderItem={(item, index) => {
            const active = item.frame_id === current?.frame_id
            const meta = queueItemMeta(item)
            return <List.Item className={active ? 'active' : ''} onClick={() => void selectImage(item.frame_id)}>
              <span className="annotation-queue-number">{queueItemNumber(page, pageSize, index)}</span>
              <img loading="lazy" src={api.getAnnotationThumbnailUrl(item.frame_id)} alt="" />
              <div className="annotation-queue-body">
                <strong title={queueItemLabel(item)}>{queueItemLabel(item)}</strong>
                <span>{meta ? `${meta} · ` : ''}{item.shape_count} 个对象</span>
                <em className={`annotation-status-text ${item.status}`}>{statusLabels[item.status]}</em>
              </div>
            </List.Item>
          }}
        />
        {total > pageSize && <div className="annotation-queue-pagination">
          <Pagination
            disabled={busy}
            size="small"
            simple
            current={page}
            pageSize={pageSize}
            total={total}
            showSizeChanger={false}
            onChange={(nextPage) => { setCurrent(undefined); dispatchInteraction({ type: 'image-change', classCount: 0 }); clearSmartSelect(); setPage(nextPage) }}
          />
        </div>}
      </aside>

      <main className="annotation-stage-panel">
        <div className="annotation-stage-bar">
          <div className="annotation-stage-identity">
            {current ? <>
              <strong title={imageContextTitle(current)}>{imageContextTitle(current)}</strong>
              <span>{imageContextMeta(current)}</span>
            </> : <span>未选择图片</span>}
          </div>
          <div className="annotation-stage-tools" data-tour="tools">
            <div className="annotation-tool-group" role="toolbar" aria-label="标注工具">
              <Tooltip title="选择 / 移动对象 (V)"><Button disabled={!current || busy} type={interaction.tool === 'select' ? 'primary' : 'default'} icon={<MousePointer2 size={15} />} onClick={() => changeTool('select')}><span className="annotation-tool-label">选择</span></Button></Tooltip>
              <Tooltip title="画矩形 (B)"><Button disabled={!current || busy || current.status === 'reviewed' || current.task_type === 'segment'} type={interaction.tool === 'box' ? 'primary' : 'default'} icon={<Box size={15} />} onClick={() => changeTool('box')}><span className="annotation-tool-label">矩形</span></Button></Tooltip>
              <Tooltip title="画多边形 (P)"><Button disabled={!current || busy || current.status === 'reviewed' || current.task_type === 'detect'} type={interaction.tool === 'polygon' ? 'primary' : 'default'} icon={<Pentagon size={15} />} onClick={() => changeTool('polygon')}><span className="annotation-tool-label">多边形</span></Button></Tooltip>
              <Tooltip title="SAM2 智能分割 (S)"><Button disabled={!current || busy || current.status === 'reviewed' || current.task_type !== 'segment'} type={interaction.tool === 'sam' ? 'primary' : 'default'} icon={<Sparkles size={15} />} onClick={() => changeTool('sam')}><span className="annotation-tool-label">智能分割</span></Button></Tooltip>
            </div>
            <Tooltip title={labelModels.length ? '用已发布模型预标注当前图片（生成待确认草稿）' : '没有可用于该任务的已发布模型'}>
              <Button disabled={!current || busy || current.status === 'reviewed' || !labelModels.length} icon={<ScanSearch size={15} />} onClick={openDetect}><span className="annotation-tool-label">模型预标注</span></Button>
            </Tooltip>
            <Tooltip title="用你配置的视觉模型检查当前标注，只给建议，不改标注">
              <Button disabled={!current || busy} icon={<ScanEye size={15} />} onClick={openAiReview}><span className="annotation-tool-label">AI 复核</span></Button>
            </Tooltip>
            <AnnotationImageEnhancementControl
              compact
              preset={imageEnhancementPreset}
              value={imageEnhancement}
              disabled={!current}
              onPresetChange={changeImageEnhancementPreset}
              onValueChange={changeImageEnhancement}
              onReset={resetImageEnhancement}
              onPreviewOriginalChange={setPreviewOriginalImage}
            />
            <div className="annotation-image-nav">
              <Tooltip title="上一张 (←)"><Button disabled={busy || !images.length} icon={<ChevronLeft size={16} />} onClick={() => moveBy(-1)} aria-label="上一张" /></Tooltip>
              <Tooltip title="下一张 (→)"><Button disabled={busy || !images.length} icon={<ChevronRight size={16} />} onClick={() => moveBy(1)} aria-label="下一张" /></Tooltip>
            </div>
          </div>
        </div>
        {!isMobile && pinnedClassKey && <ClassExamplePin context={exampleContext} onClose={() => setPinnedClassKey(undefined)} />}
        <div className="annotation-stage-canvas">
          {current ? <AnnotationCanvas image={current} imageUrl={api.getAnnotationImageUrl(current.frame_id)} imageEnhancement={resolveAnnotationImageEnhancement(imageEnhancement, previewOriginalImage)} tool={interaction.tool} objects={objects} selectedShapeId={interaction.selectedShapeId} disabled={current.status === 'reviewed' || busy} samPendingPoint={samPendingPoint} samPrompts={samPrompts} samPreviewPolygon={samPreview} samPreviewMode={samPreviewMode} onSelect={(shapeId) => dispatchInteraction({ type: 'select-shape', shapeId })} onCreate={(shapeType, coordinates) => void createShape(shapeType, coordinates)} onUpdate={updateShape} onSamPoint={samPoint} /> : <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="从左边选一张图片开始" />}
          {current && hintVisible && <div className="annotation-canvas-hint">{hint}</div>}
        </div>
        {current && current.classes.length > 0 && <div className="annotation-class-palette">
          <span className="annotation-palette-label">类别</span>
          {current.classes.map((name, index) => {
            const active = interaction.newClassId === index
            return <span className="annotation-class-palette-item" key={name}>
              <button
                type="button"
                className={active ? 'active' : ''}
                disabled={busy || current.status === 'reviewed'}
                onClick={() => dispatchInteraction({ type: 'set-new-class', classId: index })}
                title={`${index + 1} · ${name}`}
              >
                <i style={{ backgroundColor: classColor(index) }} />
                {displayNames[name] ?? name}
              </button>
              <ClassExampleTrigger classKey={name} context={exampleContext} variant="palette" />
            </span>
          })}
          <em className="annotation-palette-hint">新对象用这个类别 · 按 1–{Math.min(9, current.classes.length)} 切换</em>
        </div>}
      </main>

      <aside className="annotation-properties" data-tour="inspector">
        {current ? <AnnotationInspector
          image={current}
          displayNames={displayNames}
          exampleContext={exampleContext}
          interaction={interaction}
          objects={objects}
          busy={busy}
          positionLabel={positionLabel}
          onNewClassChange={(classId) => dispatchInteraction({ type: 'set-new-class', classId })}
          onSelectObject={(shapeId) => dispatchInteraction({ type: 'select-shape', shapeId })}
          onBeginClassEdit={(classId) => dispatchInteraction({ type: 'begin-class-edit', classId })}
          onClassDraftChange={(classId) => dispatchInteraction({ type: 'set-class-draft', classId })}
          onSaveClass={() => void saveSelectedShapeClass()}
          onCancelClassEdit={() => dispatchInteraction({ type: 'cancel-class-edit' })}
          onDeleteObject={deleteSelected}
          onStatusChange={applyStatus}
          onSetShapeStatus={setShapeStatus}
          onConfirmAllDrafts={confirmAllDrafts}
          onNext={() => moveBy(1)}
          onSetExample={() => setSetExampleOpen(true)}
          draftCount={draftCount}
          createControls={current.task_type === 'segment' && interaction.tool === 'sam' ? <div className="smart-select-panel">
            <div className="smart-select-title"><strong>智能分割（SAM2）</strong><Button type="text" size="small" onClick={clearSmartSelect} aria-label="关闭智能分割">×</Button></div>
            <label>模型</label>
            <Select value={samModel} onChange={(value) => { setSamModel(value); clearSmartSelect() }} options={[{ value: 'sam2_t.pt', label: 'SAM2 Tiny（快）' }, { value: 'sam2_s.pt', label: 'SAM2 Small' }, { value: 'sam2_b.pt', label: 'SAM2 Base（准）' }]} />
            <Segmented block value={samPreviewMode} onChange={(value) => setSamPreviewMode(value as 'polygon' | 'pixels')} options={[{ value: 'polygon', label: '只看轮廓' }, { value: 'pixels', label: '填充预览' }]} />
            <p>点击目标添加区域；点已选区域内部可排除多余部分。</p>
            <Space.Compact block><Button block disabled={!samPrompts.length || busy} icon={<Undo2 size={14} />} onClick={undoSam}>撤销点</Button><Button block disabled={!samRedo.length || busy} icon={<Redo2 size={14} />} onClick={redoSam}>重做点</Button></Space.Compact>
            <label>边缘精度</label>
            <Slider min={0} max={1} step={0.05} value={samSimplify} onChange={setSamSimplify} onChangeComplete={(value) => { if (samPrompts.length) void runSamPreview(samPrompts, value) }} /><div className="simplify-labels"><span>精细</span><span>简洁</span></div>
            <div className="smart-select-actions"><Button danger onClick={clearSmartSelect}>清空提示点</Button><Button type="primary" disabled={samPreview.length < 6 || busy} onClick={() => void finishSam()}>保存对象 (Enter)</Button></div>
          </div> : undefined}
        /> : <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="暂无图片" />}
      </aside>
    </div>

    <Modal
      title="模型预标注"
      open={detectOpen}
      okText="开始检测"
      cancelText="取消"
      confirmLoading={busy}
      okButtonProps={{ disabled: !detectModel }}
      onOk={() => void runModelDetect()}
      onCancel={() => setDetectOpen(false)}
    >
      <Space direction="vertical" style={{ width: '100%' }}>
        <Alert type="info" showIcon message={`任务类别：${current?.classes.join('、') || '未加载'}`} description="检测结果会生成为“待确认”草稿，不会直接进入导出数据集；确认或修改后才会生效。" />
        <label>检测模型</label>
        <Select
          value={detectModel}
          onChange={setDetectModel}
          options={labelModels.map((model) => ({
            value: model.model_source,
            label: `${model.name} · 可映射 ${model.mapped_classes}/${model.classes.length} 类`,
          }))}
        />
        {(() => {
          const model = labelModels.find((item) => item.model_source === detectModel)
          return model && model.unmapped_classes.length
            ? <Alert type="warning" showIcon message={`以下模型类别无法映射到任务类别，对应目标会被忽略：${model.unmapped_classes.join('、')}`} />
            : null
        })()}
        <label>置信度阈值：{detectConfidence.toFixed(2)}</label>
        <Slider min={0.05} max={0.95} step={0.05} value={detectConfidence} onChange={setDetectConfidence} />
        <label>IoU 阈值：{detectIou.toFixed(2)}</label>
        <Slider min={0.3} max={0.9} step={0.05} value={detectIou} onChange={setDetectIou} />
        {draftCount > 0 && <Alert type="warning" showIcon message={`当前图片已有 ${draftCount} 个未确认草稿`} description="新检测结果会追加到现有草稿之上，重复目标可在检查时拒绝。" />}
      </Space>
    </Modal>
    <Modal
      title="AI 标注复核"
      open={aiReviewOpen}
      width={720}
      okText={review ? '重新复核' : '开始复核'}
      cancelText="关闭"
      confirmLoading={reviewRunning}
      okButtonProps={{ disabled: !reviewConnectionId || !reviewModel || aiConnectionsLoading }}
      onOk={() => void runAiReview()}
      onCancel={() => setAiReviewOpen(false)}
    >
      <Space direction="vertical" style={{ width: '100%' }}>
        <Alert
          type="info"
          showIcon
          message="只读建议，不会改动标注"
          description="会把当前图片（最长边缩放到 1024、JPEG）和框坐标发送到你自己配置的 AI 接入点；建议需你人工判断是否采纳。"
        />
        {aiConnectionsLoading && !aiConnections.length ? <div className="ai-review-loading">正在读取接入点…</div> : null}
        {!aiConnectionsLoading && !aiConnections.length ? <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="还没有可用的 AI 接入点">
          <Button type="primary" onClick={() => { setAiReviewOpen(false); onNavigate('ai') }}>去添加接入点</Button>
        </Empty> : null}
        {aiConnections.length ? <>
          <label className="ai-review-label">接入点</label>
          <Select
            value={reviewConnectionId}
            onChange={changeReviewConnection}
            style={{ width: '100%' }}
            options={aiConnections.map((item) => ({
              value: item.id,
              label: item.enabled ? `${item.name} · 今日 ${item.today_calls} 次` : `${item.name}（已停用）`,
              disabled: !item.enabled,
            }))}
          />
          <label className="ai-review-label">模型</label>
          <Select
            value={reviewModel}
            onChange={changeReviewModel}
            style={{ width: '100%' }}
            placeholder="选择模型"
            notFoundContent="该接入点还没有模型列表，请到 AI 接入页刷新"
            options={reviewModelOptions(reviewConnection).map((item) => ({
              value: item.id,
              label: item.vision ? `${item.id} · 视觉` : item.id,
            }))}
          />
          {reviewLevelOptions.length ? <>
            <label className="ai-review-label">推理档位</label>
            <Select
              value={reviewLevel || undefined}
              onChange={(value) => setReviewLevel(value ?? '')}
              allowClear
              placeholder="跟随模型默认"
              style={{ width: '100%' }}
              options={reviewLevelOptions}
            />
          </> : null}
          {current && current.shapes.length === 0 ? <Alert type="warning" showIcon message="这张图还没有任何标注框" description="复核只能判断是否漏标，无法检查框的类别和松紧。" /> : null}
          {reviewError ? <Alert type="error" showIcon message={reviewError} /> : null}
        </> : null}
        {review ? <div className="ai-review-result">
          <div className="ai-review-head">
            <Tag color={reviewPresentation.tone === 'success' ? 'success' : reviewPresentation.tone === 'warning' ? 'warning' : 'default'}>{reviewPresentation.label}</Tag>
            <span>{reviewPresentation.detail}</span>
          </div>
          <div className="ai-review-meta">
            {review.connection_name} · {review.model}{review.level ? ` · 推理 ${review.level}` : ''} · {reviewCostLine(review)} · {formatBeijingDateTime(review.created_at)}
          </div>
          {review.findings.length ? <div className="ai-review-findings">
            {review.findings.map((finding, index) => <div className="ai-review-finding" key={`${finding.kind}-${index}`}>
              <Tag>{findingKindLabel(finding.kind)}</Tag>
              <span>{finding.message}{finding.expected_class ? `（应为：${finding.expected_class}）` : ''}</span>
              {finding.confidence != null ? <em>{Math.round(finding.confidence * 100)}%</em> : null}
              {finding.shape_id ? <Button type="link" size="small" onClick={() => focusReviewFinding(finding.shape_id as string)}>定位</Button> : null}
            </div>)}
          </div> : <p className="ai-review-empty">模型没有列出具体问题。</p>}
          {review.dropped > 0 ? <p className="ai-review-dropped">另有 {review.dropped} 条建议引用不到现有框，已按文字保留。</p> : null}
        </div> : null}
      </Space>
    </Modal>
    <Modal title="导出并发布 YOLO 数据集" open={exportOpen} confirmLoading={busy} okButtonProps={{ disabled: !resolveAnnotationTaskId(taskId, current?.task_id) || !exportName.trim() || !datasetDisplayName.trim() || !/^\d+\.\d+\.\d+$/.test(datasetVersion) || (splitMode === 'baseline' ? Boolean(validateSplitRatios(splitRatios)) : !baseReleaseId) }} onCancel={() => setExportOpen(false)} onOk={() => void exportReviewed()} okText="导出并发布">
      <Space direction="vertical" style={{ width: '100%' }}>
        <Alert type="info" showIcon message={`导出任务：${tasks.find((task) => task.id === resolveAnnotationTaskId(taskId, current?.task_id))?.display_name || resolveAnnotationTaskId(taskId, current?.task_id) || '未选择'}`} />
        <label>导出名称</label><Input value={exportName} onChange={(event) => setExportName(event.target.value)} placeholder="native-reviewed" />
        <label>数据集名称</label><Input maxLength={200} showCount value={datasetDisplayName} onChange={(event) => setDatasetDisplayName(event.target.value)} placeholder="例如：电梯标识分割数据集" />
        <label>数据集版本</label><Input value={datasetVersion} onChange={(event) => setDatasetVersion(event.target.value)} placeholder="0.1.0" />
        <label>发布模式</label>
        <Segmented
          block
          value={splitMode}
          onChange={(value) => setSplitMode(value as 'baseline' | 'incremental_train_only')}
          options={[
            { value: 'incremental_train_only', label: '增量训练版本', disabled: !baseReleases.length },
            { value: 'baseline', label: '创建新基准版本' },
          ]}
        />
        {splitMode === 'incremental_train_only' ? <>
          <label>基础数据集</label>
          <Select
            value={baseReleaseId}
            onChange={setBaseReleaseId}
            options={baseReleases.map((release) => ({
              value: release.id,
              label: `${release.display_name} v${release.version}`,
            }))}
          />
          {(() => {
            const base = baseReleases.find((release) => release.id === baseReleaseId)
            const baseTotal = base ? Object.values(base.split_counts).reduce((sum, count) => sum + count, 0) : 0
            const newTrain = Math.max(0, reviewedCount - baseTotal)
            return <Alert
              type="info"
              showIcon
              message={`基础训练集 ${base?.split_counts.train ?? 0} 张；预计新增训练数据 ${newTrain} 张`}
              description={`验证集 ${base?.split_counts.val ?? 0} 张、测试集 ${base?.split_counts.test ?? 0} 张将原样冻结；新增审核图片只进入训练集，不会重新随机划分。`}
            />
          })()}
        </> : <>
          <label>数据集划分比例</label>
          <Space.Compact block>
            <InputNumber addonBefore="训练" addonAfter="%" min={0} max={100} value={splitRatios.train} onChange={(value) => setSplitRatios((current) => ({ ...current, train: value ?? 0 }))} />
            <InputNumber addonBefore="验证" addonAfter="%" min={0} max={100} value={splitRatios.val} onChange={(value) => setSplitRatios((current) => ({ ...current, val: value ?? 0 }))} />
            <InputNumber addonBefore="测试" addonAfter="%" min={0} max={100} value={splitRatios.test} onChange={(value) => setSplitRatios((current) => ({ ...current, test: value ?? 0 }))} />
          </Space.Compact>
          {validateSplitRatios(splitRatios) ? <Alert type="error" showIcon message={validateSplitRatios(splitRatios)} /> : (() => { const counts = previewSplitCounts(reviewedCount, splitRatios); return <Alert type={reviewedCount < 3 ? 'warning' : 'info'} showIcon message={`审核通过 ${reviewedCount} 张；预计训练 ${counts.train} 张 / 验证 ${counts.val} 张 / 测试 ${counts.test} 张`} description="视频帧按源视频整组划分，实际数量可能略有偏差；非零集合必须拥有独立来源。像素完全相同的重复图片只导出一次，避免训练/验证/测试互相泄漏。" /> })()}
        </>}
      </Space>
    </Modal>
    <ClassExamplesDrawer open={examplesOpen} onClose={() => setExamplesOpen(false)} mobile={isMobile} context={exampleContext} />
    {current && <ClassExampleFromAnnotationModal open={setExampleOpen} image={current} displayNames={displayNames} onCancel={() => setSetExampleOpen(false)} onSaved={(example) => {
      setSetExampleOpen(false)
      if (activeTaskRef.current === example.task_id) setClassExamples((items) => [...items.filter((item) => item.id !== example.id), example])
      void api.listTaskClassExamples(example.task_id).then((items) => { if (activeTaskRef.current === example.task_id) setClassExamples(items) }).catch(() => message.warning('示例图已保存，但列表刷新失败，请稍后刷新'))
    }} />}
    <Drawer
      title="标注质检"
      placement="right"
      width={460}
      open={qualityOpen}
      onClose={() => setQualityOpen(false)}
      extra={<Button size="small" icon={<RefreshCw size={14} />} loading={qualityLoading} onClick={() => void loadQuality()}>重新扫描</Button>}
    >
      <AnnotationQualityPanel
        report={qualityReport}
        loading={qualityLoading}
        error={qualityError}
        onRetry={() => void loadQuality()}
        onSelectIssue={(issue) => void focusQualityIssue(issue)}
      />
    </Drawer>
  </div>
}
