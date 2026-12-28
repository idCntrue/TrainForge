import { parseServerTime } from '../../../time'
import type { TrainingRunWatchItemApiResponse } from '../../../api'

/** Statuses the backend still considers in progress. */
const ACTIVE_STATUSES = new Set(['queued', 'running', 'evaluating', 'exporting', 'verifying'])
const FINISHED_STATUSES = new Set(['completed', 'failed', 'cancelled', 'interrupted'])

const NOTIFIED_STORAGE_KEY = 'trainforge.training-notified'
const NOTIFIED_TTL_MS = 7 * 24 * 60 * 60 * 1000

export function isActiveTrainingStatus(status: string): boolean {
  return ACTIVE_STATUSES.has(status)
}

export function isFinishedTrainingStatus(status: string): boolean {
  return FINISHED_STATUSES.has(status)
}

export interface TrainingRunWatchEvent {
  item: TrainingRunWatchItemApiResponse
  /** Status seen on the previous poll, or null when the run appeared between polls. */
  previousStatus: string | null
}

/**
 * Work out which runs need a "training finished" notification.
 *
 * The shell polls the same list while training runs. A run qualifies when the
 * previous poll saw it active and this poll sees it finished. A smoke run can
 * start and finish between two polls, so a run first seen already finished is
 * also reported when it ended after the previous poll. The first poll only
 * establishes a baseline: opening the app must not replay old completions.
 */
export function trainingRunWatchEvents(
  previous: ReadonlyMap<string, string>,
  items: readonly TrainingRunWatchItemApiResponse[],
  lastPollAt: number | null,
): TrainingRunWatchEvent[] {
  const events: TrainingRunWatchEvent[] = []
  for (const item of items) {
    const prior = previous.get(item.id)
    if (prior !== undefined) {
      if (isActiveTrainingStatus(prior) && isFinishedTrainingStatus(item.status)) {
        events.push({ item, previousStatus: prior })
      }
      continue
    }
    if (lastPollAt === null || !isFinishedTrainingStatus(item.status)) continue
    const finishedAt = item.finished_at ? parseServerTime(item.finished_at) : Number.NaN
    if (Number.isFinite(finishedAt) && finishedAt > lastPollAt) {
      events.push({ item, previousStatus: null })
    }
  }
  return events
}

/** Replace the remembered statuses with the latest poll (also bounds memory). */
export function updateTrainingRunStatuses(
  previous: Map<string, string>,
  items: readonly TrainingRunWatchItemApiResponse[],
): void {
  previous.clear()
  for (const item of items) previous.set(item.id, item.status)
}

/** mAP50 for the task's primary branch, or null when the run has no metric yet. */
export function trainingRunMetricText(item: TrainingRunWatchItemApiResponse): string | null {
  const key = item.task_type === 'segment' ? 'map50_mask' : 'map50_box'
  const value = item.metrics?.[key]
  if (typeof value !== 'number' || !Number.isFinite(value)) return null
  return `mAP50 ${value.toFixed(3)}`
}

export function trainingRunNotificationText(item: TrainingRunWatchItemApiResponse): { title: string; body: string } {
  if (item.status === 'completed') {
    const progress = item.epoch != null && item.total_epochs != null
      ? `第 ${item.epoch}/${item.total_epochs} 轮完成`
      : '训练已完成'
    const metric = trainingRunMetricText(item)
    return { title: `训练完成：${item.name}`, body: [progress, metric].filter(Boolean).join(' · ') }
  }
  const label = item.status === 'cancelled'
    ? '训练已停止'
    : item.status === 'interrupted'
      ? '训练中断'
      : '训练失败'
  return { title: `${label}：${item.name}`, body: item.message || '打开训练运行页查看日志' }
}

/**
 * Run ids this browser already announced, with the time they were announced.
 *
 * Kept in localStorage so two open tabs do not show the same completion twice.
 * Entries expire after a week; a run id is never announced again once stored.
 */
export function loadNotifiedTrainingRuns(storage: Storage | null, now: number): Map<string, number> {
  const notified = new Map<string, number>()
  if (!storage) return notified
  try {
    const raw = JSON.parse(storage.getItem(NOTIFIED_STORAGE_KEY) ?? '{}') as Record<string, unknown>
    for (const [id, at] of Object.entries(raw)) {
      if (typeof at === 'number' && Number.isFinite(at) && now - at < NOTIFIED_TTL_MS) {
        notified.set(id, at)
      }
    }
  } catch {
    // Unreadable value (private mode quota, older format): start clean.
  }
  return notified
}

export function saveNotifiedTrainingRun(storage: Storage | null, id: string, now: number): void {
  if (!storage) return
  try {
    const raw = JSON.parse(storage.getItem(NOTIFIED_STORAGE_KEY) ?? '{}') as Record<string, unknown>
    const next: Record<string, number> = {}
    for (const [key, at] of Object.entries(raw)) {
      if (typeof at === 'number' && Number.isFinite(at) && now - at < NOTIFIED_TTL_MS) next[key] = at
    }
    next[id] = now
    storage.setItem(NOTIFIED_STORAGE_KEY, JSON.stringify(next))
  } catch {
    // Storage full or blocked: the in-memory set still prevents repeats this session.
  }
}
