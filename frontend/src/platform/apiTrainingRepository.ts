import { formatBeijingDateTime, parseServerTime } from '../time'
import type { TrainingApiClient, TrainingRunApiResponse } from '../api'
import type { CreateTrainingRunInput, TrainingRepository, TrainingRun } from './types'

function formatDuration(startValue: string, endValue: string): string {
  const seconds = Math.max(0, Math.floor((parseServerTime(endValue) - parseServerTime(startValue)) / 1000))
  const hours = Math.floor(seconds / 3600)
  const minutes = Math.floor((seconds % 3600) / 60)
  const remainder = seconds % 60
  return [hours, minutes, remainder].map((value) => String(value).padStart(2, '0')).join(':')
}

export function mapTrainingRun(run: TrainingRunApiResponse): TrainingRun {
  // Older runtimes recorded one epoch past the requested count; never show 289/288.
  const epoch = run.epochs > 0 ? Math.min(run.epoch ?? 0, run.epochs) : (run.epoch ?? 0)
  return {
    id: run.id,
    name: run.name,
    task: run.task_type,
    status: run.status,
    phase: run.phase,
    progress: run.progress,
    epoch,
    epochs: run.epochs,
    datasetReleaseId: run.dataset_release_id,
    datasetName: run.dataset_release_id,
    baseModel: run.base_model,
    batch: run.batch,
    imageSize: run.image_size,
    device: run.device,
    createdAt: formatBeijingDateTime(run.created_at),
    duration: formatDuration(run.created_at, run.finished_at ?? run.updated_at),
    metrics: {
      primary: run.metrics.mask_map50 ?? run.metrics.map50 ?? undefined,
      primaryLabel: run.task_type === 'segment' ? 'Mask mAP50' : 'mAP50',
      precision: run.metrics.precision ?? undefined,
      recall: run.metrics.recall ?? undefined,
      boxMap: run.metrics.map50 ?? undefined,
      maskMap: run.metrics.mask_map50 ?? undefined,
    },
    logs: [`${run.phase}: ${run.message}`],
    selectedClasses: run.selected_classes,
    classAliases: run.class_aliases,
    sourceRunId: run.source_run_id ?? undefined,
    executionMode: run.execution_mode,
    canResume: Boolean(run.can_resume),
    presetId: run.preset_id,
    patience: run.patience,
    optimizer: run.optimizer as TrainingRun['optimizer'],
    closeMosaic: run.close_mosaic,
    augmentProfile: run.augment_profile,
    augmentation: run.augmentation,
    note: run.note?.trim() || undefined,
    warnings: run.warnings ?? [],
  }
}

type TrainingRepositoryClient = Pick<TrainingApiClient,
  'listTrainingRuns' | 'getTrainingRun' | 'createTrainingRun' | 'refreshTrainingRun' |
  'cancelTrainingRun' | 'deleteTrainingRun'
>

export function createApiTrainingRepository(client: TrainingRepositoryClient): TrainingRepository {
  return {
    async listTrainingRuns(filters) {
      const runs = (await client.listTrainingRuns()).map(mapTrainingRun)
      return runs.filter((run) => (!filters.task || run.task === filters.task) && (!filters.status || run.status === filters.status))
    },
    async getTrainingRun(id) {
      return mapTrainingRun(await client.getTrainingRun(id))
    },
    async createTrainingRun(input: CreateTrainingRunInput) {
      return mapTrainingRun(await client.createTrainingRun({
        name: input.name,
        task_type: input.task,
        dataset_release_id: input.datasetReleaseId,
        base_model: input.baseModel,
        base_weight_source: input.baseWeightSource,
        base_weight_ref: input.baseWeightRef,
        weight_mapping_confirmed: input.weightMappingConfirmed,
        epochs: input.epochs,
        batch: input.batch,
        image_size: input.imageSize,
        device: input.device,
        selected_classes: input.selectedClasses ?? [],
        class_aliases: input.classAliases ?? {},
        preset_id: input.presetId ?? 'custom',
        patience: input.patience,
        optimizer: input.optimizer,
        close_mosaic: input.closeMosaic,
        augment_profile: input.augmentProfile,
        augmentation: input.augmentation,
      }))
    },
    async refreshTrainingRun(id, signal) {
      return mapTrainingRun(await client.refreshTrainingRun(id, signal))
    },
    async cancelTrainingRun(id) {
      return mapTrainingRun(await client.cancelTrainingRun(id))
    },
    async deleteTrainingRun(id, deleteArtifacts, cascade = false) {
      if (cascade) await client.deleteTrainingRun(id, deleteArtifacts, true)
      else await client.deleteTrainingRun(id, deleteArtifacts)
    },
  }
}
