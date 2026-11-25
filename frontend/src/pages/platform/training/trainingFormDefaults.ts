import type { CreateTrainingRunInput, TaskType } from '../../../platform/types'

/**
 * A readable default name so the user never has to invent one: dataset + date.
 * Formatted as "OTIS 外観巡検 11-21 训练" and only applied while the name field is empty.
 */
export function suggestedRunName(release: { display_name?: string | null; task_id: string; version?: string } | undefined, task: TaskType, now = new Date()): string {
  const base = release?.display_name?.trim() || release?.task_id?.trim() || (task === 'segment' ? '分割任务' : '检测任务')
  const month = String(now.getMonth() + 1).padStart(2, '0')
  const day = String(now.getDate()).padStart(2, '0')
  return `${base} ${month}-${day} 训练`
}

export const trainingFormInitialValues: Partial<CreateTrainingRunInput> = {
  task: 'detect',
  epochs: 150,
  batch: 2,
  imageSize: 640,
  device: 'cpu',
  presetId: 'cpu-balanced',
  patience: 25,
  optimizer: 'auto',
  closeMosaic: 10,
  augmentProfile: 'conservative',
  augmentation: {
    mosaic: 0.5,
    mixup: 0.0,
    copy_paste: 0.0,
    degrees: 5.0,
    translate: 0.1,
    scale: 0.3,
    fliplr: 0.0,
    hsv_h: 0.01,
    hsv_s: 0.5,
    hsv_v: 0.3,
  },
}
