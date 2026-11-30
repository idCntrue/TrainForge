import type { AnnotationSyncApiResponse, DatasetReleaseSummary, TaskSummary } from './api'
import type { ViewKey } from './navigation'
import type { CreateTrainingRunInput } from './platform/types'
import { reviewUrlSearch } from './pages/review/reviewUrlState'
import { trainingFormInitialValues } from './pages/platform/training/trainingFormDefaults'
import { normalizeCpuTrainingValues } from './pages/platform/training/trainingResourcePolicy'

export type WorkflowNavigationOptions = { search: string }
export type WorkflowNavigate = (view: ViewKey, options?: WorkflowNavigationOptions) => void

export function reviewHandoffSearch(batchId: string): string {
  return reviewUrlSearch({ batch: batchId, status: 'all', page: 1, search: '' })
}

export function resolveReviewTaskId(
  batchId: string | null,
  batches: Array<{ id: string; collection_id: string }>,
  collections: Array<{ id: string; task_id: string }>,
): string | undefined {
  const batch = batches.find((item) => item.id === batchId)
  return collections.find((item) => item.id === batch?.collection_id)?.task_id
}

export function annotationHandoffSearch(taskId: string): string {
  return '?' + new URLSearchParams({ task_id: taskId, sync: '1' }).toString()
}

/** Deep link from an evaluation error straight to the frame to fix. */
export function annotationFrameSearch(taskId: string, frameId: string): string {
  return '?' + new URLSearchParams({ task_id: taskId, frame_id: frameId }).toString()
}

export function parseAnnotationHandoff(search: string): { taskId: string | undefined; autoSync: boolean; frameId: string | undefined } {
  const params = new URLSearchParams(search)
  const taskId = params.get('task_id') || undefined
  return {
    taskId,
    autoSync: Boolean(taskId && params.get('sync') === '1'),
    frameId: params.get('frame_id') || undefined,
  }
}

export async function saveAndHandoff(save: () => Promise<void>, navigate: () => void): Promise<void> {
  await save()
  navigate()
}

export function createReviewSaveLock(): { isSaving: () => boolean; run: (save: () => Promise<void>) => Promise<void> } {
  let saving = false
  let request: Promise<void> | undefined
  return {
    isSaving: () => saving,
    run: (save) => {
      if (request) return request
      saving = true
      try {
        request = Promise.resolve(save()).finally(() => {
          saving = false
          request = undefined
        })
      } catch (error) {
        saving = false
        return Promise.reject(error)
      }
      return request
    },
  }
}

export function createAnnotationHandoffSync(
  taskId: string,
  sync: (taskId: string) => Promise<AnnotationSyncApiResponse>,
): () => Promise<AnnotationSyncApiResponse> {
  let request: Promise<AnnotationSyncApiResponse> | undefined
  return () => {
    if (!request) {
      request = sync(taskId).catch((error) => {
        request = undefined
        throw error
      })
    }
    return request
  }
}

export function trainingHandoffSearch(releaseId: string): string {
  return '?' + new URLSearchParams({ dataset_release_id: releaseId, create: '1' }).toString()
}

export function parseTrainingHandoff(search: string): string | undefined {
  const params = new URLSearchParams(search)
  return params.get('create') === '1' ? params.get('dataset_release_id') || undefined : undefined
}

export function trainingHandoffValues(
  releaseId: string,
  releases: Array<Pick<DatasetReleaseSummary, 'id' | 'task_id' | 'status'>>,
  tasks: Array<Pick<TaskSummary, 'id' | 'task_type' | 'classes'>>,
): Pick<CreateTrainingRunInput, 'datasetReleaseId' | 'task' | 'selectedClasses' | 'classAliases'> {
  const release = releases.find((item) => item.id === releaseId && item.status === 'published')
  if (!release) throw new Error('找不到对应的已发布数据集，请检查数据集版本。')
  const task = tasks.find((item) => item.id === release.task_id)
  if (!task) throw new Error('数据集对应的业务任务不存在，请检查任务配置。')
  return { datasetReleaseId: release.id, task: task.task_type, selectedClasses: [...task.classes], classAliases: {} }
}

export function initialTrainingHandoffValues(
  releaseId: string,
  releases: Array<Pick<DatasetReleaseSummary, 'id' | 'task_id' | 'status'>>,
  tasks: Array<Pick<TaskSummary, 'id' | 'task_type' | 'classes'>>,
): Partial<CreateTrainingRunInput> {
  const values = trainingHandoffValues(releaseId, releases, tasks)
  const defaults = structuredClone(trainingFormInitialValues)
  return {
    ...defaults,
    ...values,
    ...(defaults.device === 'cpu' ? normalizeCpuTrainingValues(values.task, defaults) : {}),
  }
}
