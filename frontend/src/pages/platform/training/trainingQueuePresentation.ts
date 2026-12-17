import type { TaskType, TrainingRun, TrainingStatus } from '../../../platform/types'

export type TrainingFilterKey = 'all' | 'active' | 'done' | 'problem'
export type TrainingStatusGroup = 'active' | 'done' | 'problem'

const groupByStatus: Record<TrainingStatus, TrainingStatusGroup> = {
  queued: 'active',
  running: 'active',
  evaluating: 'active',
  exporting: 'active',
  verifying: 'active',
  completed: 'done',
  failed: 'problem',
  cancelled: 'problem',
  interrupted: 'problem',
}

export function trainingStatusGroup(status: TrainingStatus): TrainingStatusGroup {
  return groupByStatus[status] ?? 'problem'
}

export function groupVisibleTrainingRuns(runs: TrainingRun[]) {
  return (['active', 'problem', 'done'] as const).map((group) => ({
    group,
    runs: runs.filter((run) => trainingStatusGroup(run.status) === group),
  })).filter(({ runs: items }) => items.length > 0)
}

const orderByStatus: Record<TrainingStatus, number> = {
  running: 0,
  evaluating: 1,
  exporting: 2,
  verifying: 3,
  queued: 4,
  completed: 5,
  failed: 6,
  interrupted: 7,
  cancelled: 8,
}

export function sortTrainingRuns(runs: TrainingRun[]): TrainingRun[] {
  return runs
    .map((run, index) => ({ run, index }))
    .sort((left, right) => {
      const byStatus = (orderByStatus[left.run.status] ?? 99) - (orderByStatus[right.run.status] ?? 99)
      return byStatus !== 0 ? byStatus : left.index - right.index
    })
    .map((item) => item.run)
}

export function filterTrainingRuns(runs: TrainingRun[], filter: { key: TrainingFilterKey; task?: TaskType }): TrainingRun[] {
  return sortTrainingRuns(runs.filter((run) => {
    if (filter.task && run.task !== filter.task) return false
    if (filter.key === 'all') return true
    return trainingStatusGroup(run.status) === filter.key
  }))
}

export function countTrainingRuns(runs: TrainingRun[], task?: TaskType): Record<TrainingFilterKey, number> {
  const scoped = task ? runs.filter((run) => run.task === task) : runs
  return {
    all: scoped.length,
    active: scoped.filter((run) => trainingStatusGroup(run.status) === 'active').length,
    done: scoped.filter((run) => trainingStatusGroup(run.status) === 'done').length,
    problem: scoped.filter((run) => trainingStatusGroup(run.status) === 'problem').length,
  }
}

export interface TrainingOverviewSummary {
  training: number
  queued: number
  completed: number
  problem: number
  bestCompleted?: { name: string; label: string; value: number }
}

export function summarizeTrainingRuns(runs: TrainingRun[]): TrainingOverviewSummary {
  const best = runs
    .filter((run) => run.status === 'completed' && run.metrics.primary != null)
    .sort((left, right) => (right.metrics.primary ?? 0) - (left.metrics.primary ?? 0))[0]
  return {
    training: runs.filter((run) => ['running', 'evaluating', 'exporting', 'verifying'].includes(run.status)).length,
    queued: runs.filter((run) => run.status === 'queued').length,
    completed: runs.filter((run) => run.status === 'completed').length,
    problem: runs.filter((run) => trainingStatusGroup(run.status) === 'problem').length,
    bestCompleted: best ? { name: best.name, label: best.metrics.primaryLabel, value: best.metrics.primary as number } : undefined,
  }
}

export function progressSummary(run: TrainingRun): string {
  const currentEpoch = run.epochs > 0 ? Math.min(run.epoch, run.epochs) : run.epoch
  const epoch = currentEpoch > 0 || run.status !== 'queued' ? `第 ${currentEpoch}/${run.epochs} 轮` : `${run.epochs} 轮`
  if (run.status === 'queued') return `等待开始 · ${epoch}`
  if (run.status === 'completed') return `${epoch} 已完成`
  if (run.status === 'failed') return `停在第 ${currentEpoch}/${run.epochs} 轮`
  if (run.status === 'cancelled') return `取消于第 ${currentEpoch}/${run.epochs} 轮`
  if (run.status === 'interrupted') return `中断于第 ${currentEpoch}/${run.epochs} 轮`
  return `${epoch}`
}

export function metricText(run: TrainingRun): string {
  return run.metrics.primary == null ? '--' : run.metrics.primary.toFixed(3)
}
