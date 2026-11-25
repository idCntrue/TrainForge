import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  Button,
  Drawer,
  Empty,
  Input,
  Modal,
  Segmented,
  Select,
  Space,
  Spin,
  Tag,
  Tooltip,
  message,
} from 'antd'
import { MessageSquareText, Pin, Send, Trash2 } from 'lucide-react'
import { api } from '../../api'
import type {
  AppReleaseSummary,
  FeedbackBoard as FeedbackBoardData,
  FeedbackCategory,
  FeedbackPost,
  FeedbackPostDetail,
  FeedbackStatus,
} from '../../api'
import { useAuth } from '../../auth/AuthContext'
import {
  FEEDBACK_CATEGORY_LABEL as CATEGORY_LABEL,
  FEEDBACK_STATUS_LABEL as STATUS_LABEL,
  avatarTone,
  defaultReleaseId,
  feedbackInitial as initial,
  formatFeedbackTime as formatTime,
  mergeFeedbackPage,
  patchBoardPost,
  removeBoardPost,
  unreadTotal,
  withVote,
} from './feedbackPresentation'

const CATEGORY_COLOR: Record<FeedbackCategory, string> = {
  feedback: 'blue',
  bug: 'red',
  feature: 'purple',
}

const STATUS_COLOR: Record<FeedbackStatus, string> = {
  open: 'default',
  planned: 'blue',
  doing: 'orange',
  done: 'green',
  declined: 'default',
}

const STATUS_OPTIONS = Object.entries(STATUS_LABEL).map(([value, label]) => ({ value, label }))

type StatusFilter = 'open' | 'closed' | 'all'

function PostBody({ post }: { post: FeedbackPost }) {
  return <div className="feedback-body">{post.body}</div>
}

function AuthorLine({ post }: { post: FeedbackPost }) {
  return (
    <Space size={6} wrap>
      <span className="feedback-avatar" style={{ background: avatarTone(post.author.id) }}>
        {initial(post.author.display_name)}
      </span>
      <strong className="feedback-author">{post.author.display_name}</strong>
      {post.author.is_admin && <Tag color="gold" bordered={false}>管理员</Tag>}
      <Tag color={CATEGORY_COLOR[post.category]} bordered={false}>{CATEGORY_LABEL[post.category]}</Tag>
      {post.status !== 'open' && (
        <Tag color={STATUS_COLOR[post.status]} bordered={false}>{STATUS_LABEL[post.status]}</Tag>
      )}
      <span className="feedback-meta">#{post.seq}</span>
      <span className="feedback-meta">{formatTime(post.created_at)}</span>
      {post.edited_at && <span className="feedback-meta">已编辑</span>}
    </Space>
  )
}

interface PostCardProps {
  post: FeedbackPost
  isAdmin: boolean
  expanded: boolean
  detail: FeedbackPostDetail | null
  detailLoading: boolean
  onToggle: () => void
  onLike: () => void
  onReply: (body: string) => Promise<boolean>
  onDelete: () => void
  onStatus: (status: FeedbackStatus) => void
}

function PostCard({
  post,
  isAdmin,
  expanded,
  detail,
  detailLoading,
  onToggle,
  onLike,
  onReply,
  onDelete,
  onStatus,
}: PostCardProps) {
  const [reply, setReply] = useState('')
  const [sending, setSending] = useState(false)
  const closed = post.status === 'done' || post.status === 'declined'

  const submitReply = async () => {
    const body = reply.trim()
    if (!body) return
    setSending(true)
    const ok = await onReply(body)
    setSending(false)
    if (ok) setReply('')
  }

  return (
    <article className={`feedback-post${closed ? ' is-closed' : ''}`}>
      <AuthorLine post={post} />
      <PostBody post={post} />
      <div className="feedback-actions">
        <button
          type="button"
          className={`feedback-action${post.liked_by_me ? ' is-liked' : ''}`}
          onClick={onLike}
          aria-pressed={post.liked_by_me}
          title={post.liked_by_me ? '取消点赞' : '点赞'}
        >
          👍 {post.like_count}
        </button>
        <button type="button" className="feedback-action" onClick={onToggle}>
          💬 {post.reply_count}
        </button>
        {isAdmin && (
          <Select
            size="small"
            value={post.status}
            onChange={(value) => onStatus(value as FeedbackStatus)}
            options={STATUS_OPTIONS}
            className="feedback-status-select"
            popupMatchSelectWidth={false}
          />
        )}
        <Tooltip title="删除">
          <button type="button" className="feedback-action feedback-action-danger" onClick={onDelete}>
            <Trash2 size={14} />
          </button>
        </Tooltip>
      </div>

      {expanded && (
        <div className="feedback-replies">
          {detailLoading && <Spin size="small" />}
          {detail?.events.map((event, index) => (
            <div key={`${event.kind}-${index}`} className="feedback-timeline">
              <span>{event.actor_name ?? '系统'}</span>
              {event.kind === 'created' && <span>创建了留言</span>}
              {event.kind === 'edited' && <span>编辑了内容</span>}
              {event.kind === 'status' && (
                <span>
                  将状态改为 {event.to_status ? STATUS_LABEL[event.to_status] : '—'}
                </span>
              )}
              <span className="feedback-meta">{formatTime(event.at)}</span>
            </div>
          ))}
          {detail?.replies.map((item) => (
            <div key={item.id} className="feedback-reply">
              <Space size={6} wrap>
                <span className="feedback-avatar small" style={{ background: avatarTone(item.author.id) }}>
                  {initial(item.author.display_name)}
                </span>
                <strong className="feedback-author">{item.author.display_name}</strong>
                {item.author.is_admin && <Tag color="gold" bordered={false}>管理员</Tag>}
                <span className="feedback-meta">{formatTime(item.created_at)}</span>
              </Space>
              <div className="feedback-body">{item.body}</div>
            </div>
          ))}
          <div className="feedback-reply-box">
            <Input.TextArea
              value={reply}
              onChange={(event) => setReply(event.target.value)}
              autoSize={{ minRows: 1, maxRows: 4 }}
              maxLength={1000}
              placeholder="回复这条留言…（Ctrl/⌘ + Enter 发送）"
              onKeyDown={(event) => {
                if ((event.metaKey || event.ctrlKey) && event.key === 'Enter') void submitReply()
              }}
            />
            <Button
              type="primary"
              size="small"
              icon={<Send size={14} />}
              loading={sending}
              disabled={!reply.trim()}
              onClick={() => void submitReply()}
            >
              回复
            </Button>
          </div>
        </div>
      )}
    </article>
  )
}

interface FeedbackBoardProps {
  open: boolean
  onClose: () => void
  onUnreadChange: (count: number) => void
}

export default function FeedbackBoard({ open, onClose, onUnreadChange }: FeedbackBoardProps) {
  const { user } = useAuth()
  const isAdmin = user?.role === 'super_admin'
  const [releases, setReleases] = useState<AppReleaseSummary[]>([])
  const [releaseId, setReleaseId] = useState<string | null>(null)
  const [board, setBoard] = useState<FeedbackBoardData | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [sort, setSort] = useState<'new' | 'top'>('new')
  const [category, setCategory] = useState<FeedbackCategory | 'all'>('all')
  const [status, setStatus] = useState<StatusFilter>('open')
  const [composerOpen, setComposerOpen] = useState(false)
  const [draft, setDraft] = useState('')
  const [draftCategory, setDraftCategory] = useState<FeedbackCategory>('feedback')
  const [submitting, setSubmitting] = useState(false)
  const [expanded, setExpanded] = useState<string | null>(null)
  const [detail, setDetail] = useState<FeedbackPostDetail | null>(null)
  const [detailLoading, setDetailLoading] = useState(false)
  const [notesOpen, setNotesOpen] = useState(false)
  const [notesEditing, setNotesEditing] = useState(false)
  const [notesDraft, setNotesDraft] = useState('')

  const currentRelease = useMemo(
    () => releases.find((item) => item.id === releaseId) ?? null,
    [releases, releaseId],
  )

  const refreshUnread = useCallback(async () => {
    try {
      const list = await api.appReleases()
      setReleases(list)
      onUnreadChange(unreadTotal(list))
    } catch {
      // A stale badge is acceptable; the board itself still shows its own error.
    }
  }, [onUnreadChange])

  const loadBoard = useCallback(
    async (targetReleaseId: string, options: { offset?: number; append?: boolean } = {}) => {
      setLoading(true)
      setError('')
      try {
        const next = await api.feedbackBoard(targetReleaseId, {
          sort,
          category: category === 'all' ? undefined : category,
          status,
          limit: 20,
          offset: options.offset ?? 0,
        })
        setBoard((previous) => mergeFeedbackPage(previous, next, options.append ?? false))
      } catch (reason) {
        setError(reason instanceof Error ? reason.message : '留言加载失败')
      } finally {
        setLoading(false)
      }
    },
    [sort, category, status],
  )

  useEffect(() => {
    if (!open) return
    setError('')
    void (async () => {
      try {
        const list = await api.appReleases()
        setReleases(list)
        const fallback = defaultReleaseId(list)
        setReleaseId((previous) => (previous && list.some((item) => item.id === previous) ? previous : fallback))
        onUnreadChange(unreadTotal(list))
      } catch (reason) {
        setError(reason instanceof Error ? reason.message : '版本列表加载失败')
      }
    })()
  }, [open, onUnreadChange])

  useEffect(() => {
    if (!open || !releaseId) return
    setExpanded(null)
    setDetail(null)
    void loadBoard(releaseId)
  }, [open, releaseId, loadBoard])

  useEffect(() => {
    if (!open || !releaseId) return
    // Opening a board is what marks it read for this account.
    void api
      .markFeedbackSeen(releaseId)
      .then(() => refreshUnread())
      .catch(() => undefined)
  }, [open, releaseId, refreshUnread])

  const patchPost = (postId: string, patch: Partial<FeedbackPost>) => {
    setBoard((previous) => (previous === null ? previous : patchBoardPost(previous, postId, patch)))
    setDetail((previous) =>
      previous && previous.post.id === postId
        ? { ...previous, post: { ...previous.post, ...patch } }
        : previous,
    )
  }

  const toggleLike = async (post: FeedbackPost) => {
    const liked = !post.liked_by_me
    patchPost(post.id, withVote(post, liked))
    try {
      const result = liked ? await api.voteFeedbackPost(post.id) : await api.unvoteFeedbackPost(post.id)
      patchPost(post.id, { liked_by_me: result.liked, like_count: result.like_count })
    } catch (reason) {
      patchPost(post.id, { liked_by_me: post.liked_by_me, like_count: post.like_count })
      message.error(reason instanceof Error ? reason.message : '点赞失败')
    }
  }

  const openDetail = async (post: FeedbackPost) => {
    if (expanded === post.id) {
      setExpanded(null)
      setDetail(null)
      return
    }
    setExpanded(post.id)
    setDetail(null)
    setDetailLoading(true)
    try {
      setDetail(await api.feedbackDetail(post.id))
    } catch (reason) {
      message.error(reason instanceof Error ? reason.message : '回复加载失败')
    } finally {
      setDetailLoading(false)
    }
  }

  const submitPost = async () => {
    const body = draft.trim()
    if (!releaseId || !body) return
    setSubmitting(true)
    try {
      await api.createFeedbackPost(releaseId, { category: draftCategory, body })
      setDraft('')
      setComposerOpen(false)
      setSort('new')
      setCategory('all')
      setStatus('open')
      await loadBoard(releaseId)
      message.success('已发布留言')
    } catch (reason) {
      message.error(reason instanceof Error ? reason.message : '发布失败')
    } finally {
      setSubmitting(false)
    }
  }

  const submitReply = async (post: FeedbackPost, body: string) => {
    try {
      await api.createFeedbackReply(post.id, body)
      patchPost(post.id, { reply_count: post.reply_count + 1 })
      if (expanded === post.id) setDetail(await api.feedbackDetail(post.id))
      return true
    } catch (reason) {
      message.error(reason instanceof Error ? reason.message : '回复失败')
      return false
    }
  }

  const changeStatus = async (post: FeedbackPost, next: FeedbackStatus) => {
    try {
      const updated = await api.updateFeedbackPost(post.id, { status: next })
      patchPost(post.id, { status: updated.status })
      if (expanded === post.id) setDetail(await api.feedbackDetail(post.id))
      if (releaseId) void loadBoard(releaseId)
      message.success(`状态已改为「${STATUS_LABEL[next]}」`)
    } catch (reason) {
      message.error(reason instanceof Error ? reason.message : '状态修改失败')
    }
  }

  const removePost = (post: FeedbackPost) => {
    Modal.confirm({
      title: `删除 #${post.seq} 这条留言？`,
      content: '删除后所有回复一起消失，无法在界面上恢复。',
      okText: '删除',
      okButtonProps: { danger: true },
      cancelText: '取消',
      onOk: async () => {
        try {
          await api.deleteFeedbackPost(post.id)
          setBoard((previous) => (previous === null ? previous : removeBoardPost(previous, post.id)))
          if (expanded === post.id) {
            setExpanded(null)
            setDetail(null)
          }
          void refreshUnread()
        } catch (reason) {
          message.error(reason instanceof Error ? reason.message : '删除失败')
        }
      },
    })
  }

  const saveNotes = async () => {
    if (!currentRelease) return
    try {
      const updated = await api.updateAppRelease(currentRelease.id, { notes: notesDraft })
      setReleases((previous) => previous.map((item) => (item.id === updated.id ? updated : item)))
      setNotesEditing(false)
      message.success('版本说明已更新')
    } catch (reason) {
      message.error(reason instanceof Error ? reason.message : '保存失败')
    }
  }

  const renderPost = (post: FeedbackPost) => (
    <PostCard
      key={post.id}
      post={post}
      isAdmin={isAdmin}
      expanded={expanded === post.id}
      detail={expanded === post.id ? detail : null}
      detailLoading={detailLoading && expanded === post.id}
      onToggle={() => void openDetail(post)}
      onLike={() => void toggleLike(post)}
      onReply={(body) => submitReply(post, body)}
      onDelete={() => removePost(post)}
      onStatus={(next) => void changeStatus(post, next)}
    />
  )

  return (
    <Drawer
      open={open}
      onClose={onClose}
      width="min(720px, 100vw)"
      className="feedback-drawer"
      title={
        <Space size={8}>
          <MessageSquareText size={18} />
          <span>留言板</span>
          {currentRelease && <Tag bordered={false}>{`v${currentRelease.version}`}</Tag>}
        </Space>
      }
    >
      <div className="feedback-toolbar">
        {isAdmin ? (
          <Select
            value={releaseId ?? undefined}
            onChange={(value) => setReleaseId(value)}
            options={releases.map((item) => ({
              value: item.id,
              label: `${item.version}${item.is_current ? ' · 当前' : ''}（${item.post_count}）`,
            }))}
            placeholder="选择版本"
            className="feedback-release-select"
          />
        ) : (
          <span className="feedback-current-release">
            {currentRelease ? `当前版本 v${currentRelease.version}` : '当前版本'}
          </span>
        )}
        <Button type="primary" onClick={() => setComposerOpen(true)} disabled={!releaseId}>
          写留言
        </Button>
      </div>

      {currentRelease && currentRelease.notes && (
        <div className="feedback-notes">
          <button type="button" className="feedback-notes-toggle" onClick={() => setNotesOpen(!notesOpen)}>
            版本说明 {notesOpen ? '▲' : '▼'}
          </button>
          {notesOpen && (
            <>
              <pre className="feedback-notes-body">{currentRelease.notes}</pre>
              {isAdmin && (
                <Button
                  size="small"
                  type="link"
                  onClick={() => {
                    setNotesDraft(currentRelease.notes)
                    setNotesEditing(true)
                  }}
                >
                  编辑说明
                </Button>
              )}
            </>
          )}
        </div>
      )}

      {composerOpen && (
        <div className="feedback-composer">
          <Space direction="vertical" size={8} style={{ width: '100%' }}>
            <Select
              value={draftCategory}
              onChange={(value) => setDraftCategory(value)}
              options={Object.entries(CATEGORY_LABEL).map(([value, label]) => ({ value, label }))}
              style={{ width: 120 }}
            />
            <Input.TextArea
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              autoSize={{ minRows: 3, maxRows: 8 }}
              maxLength={2000}
              showCount
              placeholder="说说这个版本用起来怎么样，或者你希望增加什么功能…"
            />
            <Space>
              <Button type="primary" loading={submitting} disabled={!draft.trim()} onClick={() => void submitPost()}>
                发布
              </Button>
              <Button onClick={() => setComposerOpen(false)}>取消</Button>
            </Space>
          </Space>
        </div>
      )}

      <div className="feedback-filters">
        <Segmented
          value={sort}
          onChange={(value) => setSort(value as 'new' | 'top')}
          options={[
            { value: 'new', label: '最新' },
            { value: 'top', label: '最热' },
          ]}
        />
        <Select
          value={category}
          onChange={(value) => setCategory(value)}
          options={[
            { value: 'all', label: '全部类别' },
            ...Object.entries(CATEGORY_LABEL).map(([value, label]) => ({ value, label })),
          ]}
          className="feedback-filter-select"
        />
        <Select
          value={status}
          onChange={(value) => setStatus(value)}
          options={[
            { value: 'open', label: '未关闭' },
            { value: 'closed', label: '已完成/不采纳' },
            { value: 'all', label: '全部状态' },
          ]}
          className="feedback-filter-select"
        />
      </div>

      {error && <div className="feedback-error">{error}</div>}

      {loading && board === null ? (
        <div className="feedback-loading"><Spin /></div>
      ) : board === null ? null : (
        <>
          {board.pinned.length > 0 && (
            <section className="feedback-pinned">
              <div className="feedback-section-title">
                <Pin size={14} />
                <span>置顶 · 点赞最高的 {board.pinned.length} 条</span>
              </div>
              {board.pinned.map(renderPost)}
            </section>
          )}

          {board.items.length === 0 && board.pinned.length === 0 ? (
            <Empty
              image={Empty.PRESENTED_IMAGE_SIMPLE}
              description="这个版本还没有留言，来说说用起来怎么样"
            >
              <Button type="primary" onClick={() => setComposerOpen(true)} disabled={!releaseId}>
                写第一条
              </Button>
            </Empty>
          ) : (
            <>
              {board.pinned.length > 0 && board.items.length > 0 && (
                <div className="feedback-section-title">最新</div>
              )}
              {board.items.map(renderPost)}
              {board.items.length < board.total && (
                <div className="feedback-more">
                  <Button loading={loading} onClick={() => releaseId && void loadBoard(releaseId, { offset: board.items.length, append: true })}>
                    加载更多
                  </Button>
                </div>
              )}
            </>
          )}
        </>
      )}

      <Modal
        open={notesEditing}
        title="编辑版本说明"
        okText="保存"
        cancelText="取消"
        onOk={() => void saveNotes()}
        onCancel={() => setNotesEditing(false)}
      >
        <Input.TextArea
          value={notesDraft}
          onChange={(event) => setNotesDraft(event.target.value)}
          autoSize={{ minRows: 6, maxRows: 16 }}
          maxLength={20000}
        />
      </Modal>
    </Drawer>
  )
}
