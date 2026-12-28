import { toBeijingDayjs } from '../../time'
import dayjs from 'dayjs'

import type {
  AppReleaseSummary,
  FeedbackBoard,
  FeedbackCategory,
  FeedbackPost,
  FeedbackStatus,
} from '../../api'

export const FEEDBACK_CATEGORY_LABEL: Record<FeedbackCategory, string> = {
  feedback: '体验',
  bug: '问题',
  feature: '需求',
}

export const FEEDBACK_STATUS_LABEL: Record<FeedbackStatus, string> = {
  open: '待评估',
  planned: '已排期',
  doing: '开发中',
  done: '已完成',
  declined: '不采纳',
}

/** Same-day timestamps only need the clock; older ones need the date too. */
export function formatFeedbackTime(value: string, now: dayjs.Dayjs = dayjs()): string {
  const at = toBeijingDayjs(value)
  if (!at) return '—'
  return at.isSame(now.tz('Asia/Shanghai'), 'day') ? at.format('HH:mm') : at.format('YYYY-MM-DD HH:mm')
}

export function feedbackInitial(name: string): string {
  return Array.from(name.trim())[0] ?? '?'
}

export function avatarTone(id: string): string {
  let hash = 0
  for (const char of id) hash = (hash * 31 + char.charCodeAt(0)) % 360
  return `hsl(${hash} 42% 46%)`
}

/**
 * Loading more appends to the list but must not repeat the pinned block:
 * pinned posts are a separate slice of the same board and only arrive on
 * the first page.
 */
export function mergeFeedbackPage(
  previous: FeedbackBoard | null,
  next: FeedbackBoard,
  append: boolean,
): FeedbackBoard {
  if (!append || previous === null) return next
  return { ...next, items: [...previous.items, ...next.items], pinned: previous.pinned }
}

/** Optimistic like state; the server response reconciles the exact count. */
export function withVote(post: FeedbackPost, liked: boolean): FeedbackPost {
  return {
    ...post,
    liked_by_me: liked,
    like_count: Math.max(0, post.like_count + (liked ? 1 : -1)),
  }
}

export function patchBoardPost(
  board: FeedbackBoard,
  postId: string,
  patch: Partial<FeedbackPost>,
): FeedbackBoard {
  const apply = (item: FeedbackPost) => (item.id === postId ? { ...item, ...patch } : item)
  return { ...board, pinned: board.pinned.map(apply), items: board.items.map(apply) }
}

export function removeBoardPost(board: FeedbackBoard, postId: string): FeedbackBoard {
  return {
    ...board,
    pinned: board.pinned.filter((item) => item.id !== postId),
    items: board.items.filter((item) => item.id !== postId),
    total: Math.max(0, board.total - 1),
  }
}

export function unreadTotal(releases: AppReleaseSummary[]): number {
  return releases.reduce((sum, item) => sum + item.unread_count, 0)
}

/** The current release first, else the newest one the API returned. */
export function defaultReleaseId(releases: AppReleaseSummary[]): string | null {
  return (releases.find((item) => item.is_current) ?? releases[0])?.id ?? null
}
