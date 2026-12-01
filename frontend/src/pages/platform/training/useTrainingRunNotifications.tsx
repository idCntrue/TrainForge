import { useEffect } from 'react'
import { Button, notification } from 'antd'

import { api, type TrainingRunWatchItemApiResponse } from '../../../api'
import { startAdaptivePolling } from '../../../polling'
import {
  loadNotifiedTrainingRuns,
  saveNotifiedTrainingRun,
  trainingRunNotificationText,
  trainingRunWatchEvents,
  updateTrainingRunStatuses,
} from './trainingRunWatch'

// Training runs for hours, so a 30-second delay after the end is invisible;
// hidden tabs poll slower but still often enough for a browser notification.
const FOREGROUND_MS = 30_000
const BACKGROUND_MS = 90_000

function showTrainingFinishedNotification(item: TrainingRunWatchItemApiResponse, onOpen: () => void) {
  const { title, body } = trainingRunNotificationText(item)
  const key = `training-${item.id}`
  const open = () => {
    notification.destroy(key)
    onOpen()
  }
  notification.open({
    key,
    message: title,
    description: body,
    placement: 'bottomRight',
    duration: 0,
    btn: (
      <Button type="primary" size="small" onClick={open}>
        查看训练结果
      </Button>
    ),
  })
  // The in-app notice only helps when a tab is visible; while the user works
  // elsewhere, use the browser's own notification (only if they allowed it).
  if (
    typeof Notification !== 'undefined'
    && Notification.permission === 'granted'
    && document.visibilityState === 'hidden'
  ) {
    try {
      const browserNotice = new Notification(title, { body, tag: key })
      browserNotice.onclick = () => {
        window.focus()
        open()
      }
    } catch {
      // Some mobile browsers only allow notifications from a service worker.
    }
  }
}

/**
 * Watch training runs from the app shell, not just the training page, so a run
 * that finishes while the user is elsewhere still announces itself.
 *
 * Polling calls a server endpoint that also pulls runner progress into the
 * registry; without it a run completed in the background would read "running"
 * until someone opens the training page.
 */
export function useTrainingRunNotifications(onOpen: () => void) {
  useEffect(() => {
    const previous = new Map<string, string>()
    let lastPollAt: number | null = null
    let storage: Storage | null = null
    try {
      storage = window.localStorage
    } catch {
      storage = null
    }
    const notified = loadNotifiedTrainingRuns(storage, Date.now())

    return startAdaptivePolling(async (signal) => {
      const payload = await api.watchTrainingRuns()
      if (signal.aborted) return
      const events = trainingRunWatchEvents(previous, payload.items, lastPollAt)
      updateTrainingRunStatuses(previous, payload.items)
      lastPollAt = Date.now()
      for (const event of events) {
        if (notified.has(event.item.id)) continue
        notified.set(event.item.id, lastPollAt)
        saveNotifiedTrainingRun(storage, event.item.id, lastPollAt)
        showTrainingFinishedNotification(event.item, onOpen)
      }
    }, {
      foregroundMs: FOREGROUND_MS,
      backgroundMs: BACKGROUND_MS,
      maxRetryMs: 120_000,
    })
  }, [onOpen])
}
