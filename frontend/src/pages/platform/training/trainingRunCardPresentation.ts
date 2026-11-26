import type { TrainingRun } from '../../../platform/types'
import { trainingStatusGroup, type TrainingStatusGroup } from './trainingQueuePresentation'

export interface TrainingGroupDefinition {
  key: TrainingStatusGroup
  label: string
  description: string
  emptyHint: string
}

export const trainingGroups: TrainingGroupDefinition[] = [
  { key: 'active', label: '进行中', description: '正在训练或排队等待的任务', emptyHint: '当前没有正在训练的任务' },
  { key: 'done', label: '已完成', description: '训练已经结束，可以注册为候选模型', emptyHint: '还没有完成的训练' },
  { key: 'problem', label: '未成功', description: '失败、中断或取消，点开查看原因', emptyHint: '没有失败或中断的记录' },
]

export interface TrainingGroupView extends TrainingGroupDefinition {
  runs: TrainingRun[]
}

/** Splits an already filtered list into the three user-facing groups, keeping the incoming order. */
export function groupTrainingRuns(runs: TrainingRun[]): TrainingGroupView[] {
  return trainingGroups.map((group) => ({
    ...group,
    runs: runs.filter((run) => trainingStatusGroup(run.status) === group.key),
  }))
}

export interface ReleaseLike {
  id: string
  task_id: string
  version: string
  display_name?: string | null
}

/**
 * Dataset label for a run. Prefers the published release's display name and avoids the
 * "OTIS 外観巡検 0.1.7 · v0.1.7" duplication when the name already carries the version.
 */
export function datasetLabel(run: TrainingRun, releases: ReleaseLike[] = []): string {
  const release = releases.find((item) => item.id === run.datasetReleaseId)
  if (!release) return run.datasetName?.trim() || run.datasetReleaseId
  const name = release.display_name?.trim() || release.task_id
  const version = release.version?.trim()
  if (!version) return name
  return name.includes(version) ? name : `${name} · v${version}`
}

export function deviceLabel(device: string): string {
  return device.startsWith('cuda') ? 'GPU' : 'CPU'
}

/** One-line configuration summary: what model, at what size, with what batch. */
export function configSummary(run: TrainingRun): string {
  // A resumed child records last.pt's absolute path as its base model; the path
  // says nothing useful on a card, the "续训" flag above already explains it.
  const model = run.executionMode === 'resume'
    ? '断点续训'
    : run.baseModel?.trim() || '自定义权重'
  return `${model} · ${run.imageSize}px · batch ${run.batch} · ${deviceLabel(run.device)}`
}

/** Short, scannable creation time: "2026/11/18 12:20:33" -> "11-18 12:20". */
export function createdLabel(createdAt: string): string {
  const match = /^(\d{4})[/-](\d{2})[/-](\d{2})[ T](\d{2}):(\d{2})/.exec(createdAt ?? '')
  if (!match) return createdAt || '时间未知'
  return `${match[2]}-${match[3]} ${match[4]}:${match[5]}`
}

/** What the user actually wants to know about the state of this run, beyond the status chip. */
export function statusNote(run: TrainingRun): string {
  switch (run.status) {
    case 'queued':
      return '轮到后自动开始'
    case 'failed':
    case 'completed':
      return `用时 ${run.duration || '未记录'}`
    case 'interrupted':
    case 'cancelled':
      return `已运行 ${run.duration || '未记录'}`
    default:
      return `已运行 ${run.duration || '计算中'}`
  }
}

export type TrainingCardAction = 'stop' | 'register' | 'diagnose' | 'resume' | 'details'

export function cardActions(run: TrainingRun): TrainingCardAction[] {
  if (['queued', 'running', 'evaluating', 'exporting', 'verifying'].includes(run.status)) return ['stop', 'details']
  if (run.status === 'completed') return ['register', 'details']
  // Resume is the cheapest way out of a failed/interrupted run, so it leads;
  // the button only appears when the backend found a surviving checkpoint.
  if (run.status === 'failed') return run.canResume ? ['resume', 'diagnose'] : ['diagnose']
  if (run.status === 'interrupted') return run.canResume ? ['resume', 'details'] : ['details']
  return ['details']
}

export function strongestCompleted(runs: TrainingRun[]): TrainingRun | undefined {
  return runs
    .filter((run) => run.status === 'completed' && run.metrics.primary != null)
    .sort((left, right) => (right.metrics.primary ?? 0) - (left.metrics.primary ?? 0))[0]
}
