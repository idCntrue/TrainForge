import type { DashboardSummary, InferenceRunApiResponse, ModelVersionApiResponse, TrainingRunApiResponse, WorkspaceOverview } from '../api'
import { mapTrainingRun } from './apiTrainingRepository'
import type { CreateInferenceRunInput, DashboardData, InferenceRun, ModelArtifact, ModelFilters, PlatformRepository } from './types'
import { gateDefinition } from '../pages/platform/modelGateDiagnostics'

export interface PlatformApiClient {
  dashboard(): Promise<DashboardSummary>
  listTrainingRuns(): Promise<TrainingRunApiResponse[]>
  listModelVersions(): Promise<ModelVersionApiResponse[]>
  listInferenceRuns(): Promise<InferenceRunApiResponse[]>
  createInferenceRun(input: { model_version_id: string; mode: 'image' | 'batch' | 'video' | 'mixed'; runtime: 'pt' | 'onnx'; sources: string[]; confidence: number }): Promise<InferenceRunApiResponse>
}

function primaryMetric(model: ModelVersionApiResponse): [string, number] {
  const candidates = model.task_type === 'segment'
    ? [['Mask mAP50', model.metrics.mask_map50], ['mAP50', model.metrics.map50]]
    : [['Box mAP50', model.metrics.box_map50], ['mAP50', model.metrics.map50]]
  const found = candidates.find(([, value]) => typeof value === 'number')
  return found ? [found[0] as string, found[1] as number] : ['mAP50', 0]
}

export function mapModel(model: ModelVersionApiResponse): ModelArtifact {
  const [metricLabel, metric] = primaryMetric(model)
  const artifacts = Object.entries(model.artifacts)
  return {
    id: model.id, name: model.name, version: model.version, task: model.task_type, status: model.status,
    datasetReleaseId: model.dataset_release_id, datasetName: model.dataset_release_id, trainingRunId: model.training_run_id,
    primaryMetric: metric, primaryMetricLabel: metricLabel,
    sizeMb: Math.round(artifacts.reduce((sum, [, item]) => sum + (item.size_bytes ?? 0), 0) / 1024 / 1024 * 10) / 10,
    formats: artifacts.map(([format]) => format.toUpperCase()), publishedAt: model.published_at ?? undefined, createdAt: model.created_at,
    baseModel: '-', weightHash: model.artifacts.pt?.sha256 ?? '-', environment: Object.entries(model.environment).map(([key, value]) => `${key} ${value}`).join(', ') || '-',
    artifacts: Object.fromEntries(artifacts.map(([key, item]) => [key, { path: item.path, sha256: item.sha256, sizeBytes: item.size_bytes, exists: item.exists }])),
    gates: Object.entries(model.gates).map(([key, passed]) => {
      const definition = gateDefinition(key)
      return { key, label: definition.label, status: passed ? 'passed' : 'blocked', detail: passed ? '已通过' : '未通过', advisory: definition.advisory }
    }),
    gateReportPath: model.gate_report_path ?? undefined,
    qualityReport: model.quality_report ?? undefined,
  }
}

export function mapInference(run: InferenceRunApiResponse): InferenceRun {
  const media = run.result?.media ?? []
  const items = run.result?.items ?? []
  // 视频结果的逐帧明细可以不下发，只给汇总：帧数 / 目标数 / 平均单帧耗时
  const truncated = run.result?.items_truncated ? {
    itemCount: run.result.item_count ?? 0,
    detectionCount: run.result.detection_count ?? 0,
    averageInferenceMs: run.result.average_inference_ms ?? 0,
  } : undefined
  const results = run.result?.sources ? run.result.sources.map((source) => {
    const frames = source.item_indexes.map((index) => items[index]).filter((item) => item?.source === source.source)
    const first = frames[0]
    return {
      sourceName: source.source, kind: source.kind, status: source.status, error: source.error,
      sourceIndex: source.index, itemsTruncated: !!truncated, itemCount: source.item_count,
      detections: source.detections_count, frameCount: source.frame_count,
      frames: source.kind === 'video' ? frames.map((item, index) => ({ index, detections: item.detections.length })) : undefined,
      rawItems: frames,
      detectionItems: source.kind === 'image' ? (first?.detections ?? []).map((detection) => ({ classId: detection.class_id, className: detection.class_name, confidence: detection.confidence, box: detection.box, polygon: detection.polygon })) : [],
      durationMs: source.duration_ms ?? 0, summary: `${source.detections_count} 个目标`, mediaPath: source.media_path ?? undefined,
      rawOnnxOutput: first?.raw_onnx_output && { input: first.raw_onnx_output.input, outputs: first.raw_onnx_output.outputs, previewLimit: first.raw_onnx_output.preview_limit },
      rawOnnxOutputError: first?.raw_onnx_output_error,
    }
  }) : run.mode === 'video' && (items.length || truncated)
    ? [{
      sourceName: run.sources[0],
      kind: 'video' as const,
      frameCount: truncated ? truncated.itemCount : items.length,
      frames: items.map((item, index) => ({ index, detections: item.detections.length })),
      rawItems: items,
      detections: truncated ? truncated.detectionCount : items.reduce((sum, item) => sum + item.detections.length, 0),
      detectionItems: [],
      durationMs: truncated ? truncated.averageInferenceMs : items.reduce((sum, item) => sum + (item.speed?.inference ?? 0), 0) / items.length,
      summary: `${truncated ? truncated.itemCount : items.length} 帧，${truncated ? truncated.detectionCount : items.reduce((sum, item) => sum + item.detections.length, 0)} 个目标`,
      mediaPath: media[0],
    }]
    : items.map((item, index) => ({
      sourceName: run.sources[index] ?? item.source,
      detections: item.detections.length,
      detectionItems: item.detections.map((detection) => ({
        classId: detection.class_id,
        className: detection.class_name,
        confidence: detection.confidence,
        box: detection.box,
        polygon: detection.polygon,
      })),
      durationMs: item.speed?.inference ?? 0,
      summary: `${item.detections.length} 个目标`,
      mediaPath: item.media_path ?? media[index],
      rawOnnxOutput: item.raw_onnx_output && {
        input: item.raw_onnx_output.input,
        outputs: item.raw_onnx_output.outputs,
        previewLimit: item.raw_onnx_output.preview_limit,
      },
      rawOnnxOutputError: item.raw_onnx_output_error,
    }))
  return {
    id: run.id, mode: run.mode, task: 'detect', modelId: run.model_version_id ?? run.imported_model_id ?? '', runtime: run.runtime, status: run.status,
    confidence: run.confidence, createdAt: run.created_at, sourceNames: run.sources,
    results,
  }
}

/**
 * Build the dashboard view model from the aggregate overview the shell already
 * fetched, so opening the home page does not repeat four round trips.
 * Counts come from server-side totals rather than the (bounded) list lengths.
 */
export function dashboardDataFromOverview(overview: WorkspaceOverview): DashboardData {
  const runs = overview.training_runs.items.map(mapTrainingRun)
  const mappedModels = overview.models.items.map(mapModel)
  return {
    totals: {
      tasks: overview.summary.tasks,
      dataSources: overview.summary.video_collections + overview.summary.frame_batches,
      datasetReleases: overview.summary.dataset_releases,
      trainingRuns: overview.training_runs.total,
      models: overview.models.total,
      publishedModels: mappedModels.filter((model) => model.status === 'published').length,
      inferenceRuns: overview.inference_runs.total,
    },
    activeRun: runs.find((run) => ['running', 'evaluating', 'exporting', 'verifying'].includes(run.status)),
    recentRuns: runs.slice(0, 4),
    recentModels: mappedModels.slice(0, 4),
  }
}

export function createApiPlatformRepository(client: PlatformApiClient): Pick<PlatformRepository, 'getDashboard' | 'listModels' | 'getModel' | 'createInferenceRun'> {
  async function models(filters: ModelFilters = {}) {
    return (await client.listModelVersions()).map(mapModel).filter((model) => (!filters.task || model.task === filters.task) && (!filters.status || model.status === filters.status))
  }
  return {
    async getDashboard() {
      const [summary, backendRuns, backendModels, inferenceRuns] = await Promise.all([client.dashboard(), client.listTrainingRuns(), client.listModelVersions(), client.listInferenceRuns()])
      const runs = backendRuns.map(mapTrainingRun)
      const mappedModels = backendModels.map(mapModel)
      return { totals: { tasks: summary.tasks, dataSources: summary.video_collections + summary.frame_batches, datasetReleases: summary.dataset_releases, trainingRuns: runs.length, models: mappedModels.length, publishedModels: mappedModels.filter((model) => model.status === 'published').length, inferenceRuns: inferenceRuns.length }, activeRun: runs.find((run) => ['running', 'evaluating', 'exporting', 'verifying'].includes(run.status)), recentRuns: runs.slice(0, 4), recentModels: mappedModels.slice(0, 4) }
    },
    listModels: models,
    async getModel(id: string) { return (await models()).find((model) => model.id === id) },
    async createInferenceRun(input: CreateInferenceRunInput) {
      const mapped = mapInference(await client.createInferenceRun({ model_version_id: input.modelId, mode: input.mode, runtime: input.runtime, sources: input.sourceNames, confidence: input.confidence }))
      return { ...mapped, task: input.task }
    },
  }
}
