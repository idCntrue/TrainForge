import { describe, expect, it, vi } from 'vitest'

import type { InferenceRunApiResponse, WorkspaceOverview } from '../api'
import { createApiPlatformRepository, dashboardDataFromOverview, mapInference } from './apiPlatformRepository'

const model = {
  id: 'model-001', name: 'Example Segment', version: '0.1.0', task_type: 'segment', training_run_id: 'training-001',
  dataset_release_id: 'dataset-001', selected_classes: ['door'], class_aliases: {}, metrics: { mask_map50: 0.42 }, status: 'published',
  gates: { training: true, pt: true, onnx: true, consistency: true },
  artifacts: { pt: { path: 'best.pt', sha256: 'abc', size_bytes: 5_000_000, exists: true }, onnx: { path: 'best.onnx', sha256: 'def', size_bytes: 10_000_000, exists: true } },
  environment: { ultralytics: '8.4.94' }, gate_report_path: 'report.json', created_at: '2026-07-14T00:00:00Z', updated_at: '2026-07-14T00:00:00Z', published_at: '2026-07-14T00:01:00Z', archived_at: null,
}

const inference = {
  id: 'inference-001', model_version_id: 'model-001', imported_model_id: null, mode: 'image', runtime: 'pt', sources: ['D:\\managed\\input.jpg'], confidence: 0.25,
  status: 'completed', progress: 100, message: 'Completed', output_directory: 'outputs', result_path: 'result.json',
  result: { items: [{ source: 'image0.jpg', detections: [{ class_id: 0, class_name: 'door', confidence: 0.92, box: [10, 20, 30, 40], polygon: [0.1, 0.2, 0.3, 0.2, 0.3, 0.4] }], speed: { inference: 12.5 }, raw_onnx_output: { input: { name: 'images', shape: [1, 3, 640, 640], dtype: 'float32' }, outputs: [{ name: 'output0', shape: [1, 300, 38], dtype: 'float32', elements: 11400, min: 0, max: 640, preview: [0.1] }], preview_limit: 256 } }], media: ['annotated.jpg'] },
  created_at: '2026-07-14T00:02:00Z', updated_at: '2026-07-14T00:02:01Z', finished_at: '2026-07-14T00:02:01Z',
} satisfies InferenceRunApiResponse

function client() {
  return {
    dashboard: vi.fn().mockResolvedValue({ tasks: 2, video_collections: 3, frame_batches: 4, dataset_releases: 1 }),
    listTrainingRuns: vi.fn().mockResolvedValue([]),
    listModelVersions: vi.fn().mockResolvedValue([model]),
    listInferenceRuns: vi.fn().mockResolvedValue([inference]),
    createInferenceRun: vi.fn().mockResolvedValue(inference),
  }
}

describe('API platform repository', () => {
  it('builds dashboard totals from real model and inference resources', async () => {
    const repository = createApiPlatformRepository(client())
    const dashboard = await repository.getDashboard()
    expect(dashboard.gpu).toBeUndefined()
    expect(dashboard.totals).toEqual({ tasks: 2, dataSources: 7, datasetReleases: 1, trainingRuns: 0, models: 1, publishedModels: 1, inferenceRuns: 1 })
    expect(dashboard.recentModels[0].id).toBe('model-001')
  })

  it('builds the dashboard from the aggregate overview without repeating requests', () => {
    const overview = {
      summary: { tasks: 2, video_collections: 3, video_assets: 10, frame_batches: 4, annotation_exports: 1, dataset_releases: 5 },
      tasks: [],
      collections: { items: [], total: 3, limit: 50 },
      releases: { items: [], total: 5, limit: 50 },
      training_runs: { items: [], total: 12, limit: 50 },
      models: { items: [model], total: 40, limit: 100 },
      inference_runs: { items: [], total: 52, limit: 50 },
      health: {},
    } as unknown as WorkspaceOverview
    const data = dashboardDataFromOverview(overview)
    expect(data.totals).toEqual({
      tasks: 2,
      dataSources: 7,
      datasetReleases: 5,
      trainingRuns: 12,
      models: 40,
      publishedModels: 1,
      inferenceRuns: 52,
    })
    expect(data.recentModels[0].id).toBe('model-001')
  })

  it('maps published model artifacts, gates and metrics', async () => {
    const repository = createApiPlatformRepository(client())
    const models = await repository.listModels({ task: 'segment', status: 'published' })
    expect(models[0]).toMatchObject({ id: 'model-001', task: 'segment', formats: ['PT', 'ONNX'], weightHash: 'abc', primaryMetric: 0.42 })
    expect(models[0].gateReportPath).toBe('report.json')
    expect(models[0].artifacts.pt).toMatchObject({ path: 'best.pt', exists: true })
    expect(models[0].gates.find((gate) => gate.key === 'consistency')).toMatchObject({ label: 'PT 与 ONNX 推理一致性', advisory: false })
    expect(models[0].gates.every((gate) => gate.status === 'passed')).toBe(true)
  })

  it('submits inference runtime and source paths and maps results', async () => {
    const apiClient = client()
    const repository = createApiPlatformRepository(apiClient)
    const run = await repository.createInferenceRun({ mode: 'image', task: 'segment', modelId: 'model-001', runtime: 'pt', confidence: 0.25, sourceNames: ['input.jpg'] })
    expect(apiClient.createInferenceRun).toHaveBeenCalledWith({ model_version_id: 'model-001', mode: 'image', runtime: 'pt', sources: ['input.jpg'], confidence: 0.25 })
    expect(run.results[0]).toMatchObject({ sourceName: 'D:\\managed\\input.jpg', detections: 1, durationMs: 12.5, mediaPath: 'annotated.jpg' })
    expect(run.results[0].detectionItems[0]).toEqual({
      classId: 0,
      className: 'door',
      confidence: 0.92,
      box: [10, 20, 30, 40],
      polygon: [0.1, 0.2, 0.3, 0.2, 0.3, 0.4],
    })
    expect(run.results[0].rawOnnxOutput).toMatchObject({
      input: { name: 'images', shape: [1, 3, 640, 640] },
      outputs: [{ name: 'output0', elements: 11400, preview: [0.1] }],
      previewLimit: 256,
    })
  })

  it('renders video runs from the summary when per-frame items are not sent', () => {
    const run = mapInference({
      ...inference,
      mode: 'video',
      sources: ['D:\\managed\\clip.mp4'],
      result: {
        items: [],
        media: ['annotated/clip.mp4'],
        items_truncated: true,
        item_count: 3521,
        detection_count: 8299,
        average_inference_ms: 18.4,
      },
    })
    expect(run.results).toHaveLength(1)
    expect(run.results[0]).toMatchObject({
      sourceName: 'D:\\managed\\clip.mp4',
      detections: 8299,
      durationMs: 18.4,
      summary: '3521 帧，8299 个目标',
      mediaPath: 'annotated/clip.mp4',
    })
  })

  it('groups mixed frame items by source and retains failures', () => {
    const makeSource = (index: number, kind: 'image' | 'video', source: string, item_indexes: number[], status: 'completed' | 'failed' = 'completed') => ({ index, kind, source, status, error: status === 'failed' ? '视频损坏' : null, item_indexes, detections_count: item_indexes.length, frame_count: kind === 'video' ? item_indexes.length : null, media_path: status === 'failed' ? null : `${source}.out`, duration_ms: 12 })
    const run = mapInference({ ...inference, mode: 'mixed', sources: ['a.jpg', 'b.mp4', 'c.mp4'], result: {
      items: [{ source: 'a.jpg', detections: [] }, { source: 'b.mp4', detections: [] }, { source: 'b.mp4', detections: [] }], media: [],
      sources: [makeSource(0, 'image', 'a.jpg', [0]), makeSource(1, 'video', 'b.mp4', [1, 2]), makeSource(2, 'video', 'c.mp4', [], 'failed')],
    } })
    expect(run.results).toHaveLength(3)
    expect(run.results[1]).toMatchObject({ kind: 'video', frameCount: 2, frames: [{ index: 0, detections: 0 }, { index: 1, detections: 0 }] })
    expect(run.results[2]).toMatchObject({ status: 'failed', error: '视频损坏' })
  })

  it('maps mixed summaries without pretending that frame details were loaded', () => {
    const run = mapInference({ ...inference, mode: 'mixed', sources: ['a.jpg', 'b.mp4'], result: {
      items: [], items_truncated: true, item_count: 102, detection_count: 5, media: [],
      sources: [
        { index: 0, kind: 'image', source: 'a.jpg', status: 'completed', error: null, item_indexes: [], item_count: 1, detections_count: 1, frame_count: null, media_path: 'a.out', duration_ms: 1 },
        { index: 1, kind: 'video', source: 'b.mp4', status: 'completed', error: null, item_indexes: [], item_count: 101, detections_count: 4, frame_count: 101, media_path: 'b.out', duration_ms: 2 },
      ],
    } })
    expect(run.results[1]).toMatchObject({ sourceIndex: 1, itemCount: 101, itemsTruncated: true, frames: [], detections: 4 })
  })
})
