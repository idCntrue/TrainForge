import dayjs from 'dayjs'
import { describe, expect, it } from 'vitest'

import type { AppReleaseSummary, FeedbackBoard, FeedbackPost } from '../../api'
import {
  avatarTone,
  defaultReleaseId,
  feedbackInitial,
  formatFeedbackTime,
  mergeFeedbackPage,
  patchBoardPost,
  removeBoardPost,
  unreadTotal,
  withVote,
} from './feedbackPresentation'

function post(id: string, overrides: Partial<FeedbackPost> = {}): FeedbackPost {
  return {
    id,
    seq: Number(id.replace(/\D/g, '')) || 1,
    release_id: 'release-1',
    category: 'feedback',
    body: `留言 ${id}`,
    status: 'open',
    edited_at: null,
    created_at: '2026-11-19T08:00:00Z',
    updated_at: '2026-11-19T08:00:00Z',
    author: { id: 'u1', display_name: 'Alice', is_admin: false, is_deleted: false },
    like_count: 1,
    reply_count: 0,
    liked_by_me: false,
    ...overrides,
  }
}

function release(id: string, overrides: Partial<AppReleaseSummary> = {}): AppReleaseSummary {
  return {
    id,
    version: id,
    title: `${id} 版本`,
    notes: '',
    published_at: '2026-11-19T00:00:00Z',
    is_current: false,
    post_count: 0,
    unread_count: 0,
    ...overrides,
  }
}

function board(overrides: Partial<FeedbackBoard> = {}): FeedbackBoard {
  return {
    release: release('release-1', { is_current: true }),
    pinned: [],
    items: [],
    total: 0,
    counts: {
      category: { feedback: 0, bug: 0, feature: 0 },
      status: { open: 0, planned: 0, doing: 0, done: 0, declined: 0 },
    },
    ...overrides,
  }
}

describe('mergeFeedbackPage', () => {
  it('replaces the board on a fresh load', () => {
    const previous = board({ items: [post('p1')], total: 3, pinned: [post('p9')] })
    const next = board({ items: [post('p2')], total: 3 })
    const merged = mergeFeedbackPage(previous, next, false)
    expect(merged.items.map((item) => item.id)).toEqual(['p2'])
    expect(merged.pinned).toEqual([])
  })

  it('appends a later page and keeps the pinned block from page one', () => {
    const pinned = [post('p9', { like_count: 5 })]
    const previous = board({ items: [post('p1'), post('p2')], pinned, total: 4 })
    const next = board({ items: [post('p3'), post('p4')], total: 4 })
    const merged = mergeFeedbackPage(previous, next, true)
    expect(merged.items.map((item) => item.id)).toEqual(['p1', 'p2', 'p3', 'p4'])
    expect(merged.pinned).toEqual(pinned)
  })

  it('treats the first load as a replace even when append was requested', () => {
    expect(mergeFeedbackPage(null, board({ items: [post('p1')] }), true).items).toHaveLength(1)
  })
})

describe('withVote', () => {
  it('adds a like and marks the post as liked by me', () => {
    const voted = withVote(post('p1', { like_count: 2 }), true)
    expect(voted.like_count).toBe(3)
    expect(voted.liked_by_me).toBe(true)
  })

  it('never drops the counter below zero', () => {
    const result = withVote(post('p1', { like_count: 0, liked_by_me: true }), false)
    expect(result.like_count).toBe(0)
    expect(result.liked_by_me).toBe(false)
  })
})

describe('board patching helpers', () => {
  it('patches the same post in the pinned block and the main list', () => {
    const target = post('p1', { status: 'open' })
    const patched = patchBoardPost(
      board({ pinned: [target], items: [post('p2'), post('p1', { like_count: 2 })] }),
      'p1',
      { status: 'planned' },
    )
    expect(patched.pinned[0].status).toBe('planned')
    expect(patched.items[1].status).toBe('planned')
    expect(patched.items[0].status).toBe('open')
  })

  it('removes a post and decrements total without going negative', () => {
    const removed = removeBoardPost(
      board({ pinned: [post('p1')], items: [post('p2')], total: 1 }),
      'p1',
    )
    expect(removed.pinned).toEqual([])
    expect(removed.items.map((item) => item.id)).toEqual(['p2'])
    expect(removed.total).toBe(0)
    expect(removeBoardPost(board({ total: 0 }), 'missing').total).toBe(0)
  })
})

describe('release selection and unread totals', () => {
  it('sums unread counts across releases', () => {
    expect(
      unreadTotal([
        release('a', { unread_count: 2 }),
        release('b', { unread_count: 0 }),
        release('c', { unread_count: 3 }),
      ]),
    ).toBe(5)
    expect(unreadTotal([])).toBe(0)
  })

  it('prefers the current release, otherwise falls back to the newest', () => {
    expect(defaultReleaseId([release('new'), release('current', { is_current: true })])).toBe('current')
    expect(defaultReleaseId([release('newest'), release('older')])).toBe('newest')
    expect(defaultReleaseId([])).toBeNull()
  })
})

describe('small presentation helpers', () => {
  it('shows only the clock for today and the full date otherwise', () => {
    const now = dayjs('2026-11-19T04:00:00Z')
    expect(formatFeedbackTime('2026-11-19T08:05:00', now)).toBe('16:05')
    expect(formatFeedbackTime('2026-11-18T08:05:00', now)).toBe('2026-11-18 16:05')
  })

  it('builds an avatar initial and a stable tone per author id', () => {
    expect(feedbackInitial('陈诺')).toBe('陈')
    expect(feedbackInitial('  bob ')).toBe('b')
    expect(feedbackInitial('')).toBe('?')
    expect(avatarTone('user-1')).toBe(avatarTone('user-1'))
  })
})
