import type { CreateTrainingRunInput } from '../../../platform/types'

export const trainingCreationSteps = [
  { title: '数据与模型', fields: ['name', 'task', 'datasetReleaseId', 'baseModel', 'selectedClasses', 'classAliases'] },
  { title: '训练设置', fields: ['presetId', 'epochs', 'batch', 'imageSize', 'patience', 'optimizer', 'closeMosaic', 'device'] },
  { title: '数据增强', fields: ['augmentProfile', 'augmentation'] },
  { title: '确认启动', fields: [] },
] as const

const presetLabels: Record<NonNullable<CreateTrainingRunInput['presetId']>, string> = {
  smoke: '流程验证',
  'cpu-balanced': 'CPU 均衡',
  'gpu-quality': 'GPU 高质量',
  custom: '自定义',
}

export function moveWizardStep(current: number, delta: number): number {
  return Math.max(0, Math.min(trainingCreationSteps.length - 1, current + delta))
}

function deviceText(device: string | undefined): string {
  if (!device) return 'CPU'
  return device.startsWith('cuda') ? `${device}（GPU）` : 'CPU'
}

export function buildConfirmationRows(input: Partial<CreateTrainingRunInput>, datasetLabel?: string) {
  return [
    { label: '训练名称', value: input.name || '未填写' },
    { label: '任务类型', value: input.task === 'segment' ? '实例分割' : '目标检测' },
    { label: '数据集版本', value: datasetLabel || input.datasetReleaseId || '未选择' },
    { label: '基础模型', value: input.baseModel || (input.task === 'segment' ? '上次上传的自定义权重' : '未选择') },
    { label: '训练轮次', value: `${input.epochs ?? '-'} 轮` },
    { label: '每批图片数', value: String(input.batch ?? '-') },
    { label: '输入尺寸', value: `${input.imageSize ?? '-'} px` },
    { label: '训练设备', value: deviceText(input.device) },
    { label: '训练方案', value: presetLabels[input.presetId ?? 'custom'] },
    { label: '提前停止耐心值', value: input.patience === 0 ? '已关闭' : `${input.patience ?? '-'} 轮` },
    { label: '优化器', value: !input.optimizer || input.optimizer === 'auto' ? '自动选择' : input.optimizer },
    { label: 'Mosaic 收尾', value: (input.closeMosaic ?? 0) > 0 ? `最后 ${input.closeMosaic} 轮关闭` : '全程开启' },
    { label: '数据增强', value: input.augmentProfile === 'conservative' ? '保守（贴近真实场景）' : '标准（更强的通用增强）' },
  ]
}

export function describeEarlyStopping(input: { requestedEpochs: number; completedEpochs: number; bestEpoch: number | null; patience: number; stoppedEarly: boolean }): string {
  if (input.stoppedEarly && input.bestEpoch !== null) {
    return `最佳轮次 ${input.bestEpoch}，连续 ${input.patience} 轮未改善，于第 ${input.completedEpochs} 轮提前停止。训练正常完成，候选模型使用 best.pt。`
  }
  return `已完成 ${input.completedEpochs} 轮（计划 ${input.requestedEpochs} 轮），候选模型使用 best.pt。`
}
