from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import case, delete, func, select
from sqlalchemy.exc import IntegrityError

from yolo_factory.auth.models import ROLE_SUPER_ADMIN, STATUS_ACTIVE, User
from yolo_factory.auth.models import AuditEvent
from yolo_factory.feedback.models import (
    CATEGORIES,
    CLOSED_STATUSES,
    OPEN_STATUSES,
    PINNED_LIMIT,
    STATUSES,
    TARGET_POST,
    STATUS_OPEN,
    AppRelease,
    FeedbackPost,
    FeedbackRead,
    FeedbackReply,
    FeedbackVote,
)
from yolo_factory.feedback.schemas import (
    Actor,
    AppReleaseSummary,
    FeedbackAuthorResponse,
    FeedbackBoardResponse,
    FeedbackEventResponse,
    FeedbackPostDetailResponse,
    FeedbackPostResponse,
    FeedbackReplyResponse,
)
from yolo_factory.registry.database import Registry, session_scope
from yolo_factory.registry.models import utc_now

LOCAL_ACTOR_ID = "local-operator"
LOCAL_ACTOR_USERNAME = "local-operator"
LOCAL_ACTOR_NAME = "本机用户"

RATE_LIMIT_WINDOW = timedelta(seconds=60)
RATE_LIMIT_MAX = 15


def _rate_limit_max() -> int:
    raw = os.environ.get("YOLO_FACTORY_FEEDBACK_RATE_LIMIT")
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return RATE_LIMIT_MAX


class FeedbackError(Exception):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def ensure_local_actor(registry: Registry) -> None:
    """Create a stand-in author so the board works when auth is disabled."""
    with session_scope(registry) as session:
        user = session.get(User, LOCAL_ACTOR_ID)
        if user is not None:
            return
        from yolo_factory.auth.passwords import hash_password

        now = utc_now()
        session.add(
            User(
                id=LOCAL_ACTOR_ID,
                username=LOCAL_ACTOR_USERNAME,
                password_hash=hash_password(uuid.uuid4().hex),
                display_name=LOCAL_ACTOR_NAME,
                role="member",
                status=STATUS_ACTIVE,
                must_change_password=False,
                created_at=now,
                password_changed_at=now,
                updated_at=now,
            )
        )


def local_actor() -> Actor:
    return Actor(
        id=LOCAL_ACTOR_ID,
        username=LOCAL_ACTOR_USERNAME,
        display_name=LOCAL_ACTOR_NAME,
        is_super_admin=False,
    )


# ---------------------------------------------------------------- helpers


def _like_count_sq():
    return (
        select(func.count())
        .select_from(FeedbackVote)
        .where(
            FeedbackVote.target_type == TARGET_POST,
            FeedbackVote.target_id == FeedbackPost.id,
        )
        .correlate(FeedbackPost)
        .scalar_subquery()
    )


def _reply_count_sq():
    return (
        select(func.count())
        .select_from(FeedbackReply)
        .where(
            FeedbackReply.post_id == FeedbackPost.id,
            FeedbackReply.deleted_at.is_(None),
        )
        .correlate(FeedbackPost)
        .scalar_subquery()
    )


def _liked_sq(actor: Actor):
    return (
        select(func.count())
        .select_from(FeedbackVote)
        .where(
            FeedbackVote.target_type == TARGET_POST,
            FeedbackVote.target_id == FeedbackPost.id,
            FeedbackVote.user_id == actor.id,
        )
        .correlate(FeedbackPost)
        .scalar_subquery()
    )


def _author(user: User | None, *, is_deleted: bool = False) -> FeedbackAuthorResponse:
    if user is None:
        return FeedbackAuthorResponse(
            id="unknown", display_name="已注销用户", is_admin=False, is_deleted=True
        )
    return FeedbackAuthorResponse(
        id=user.id,
        display_name=user.display_name or user.username,
        is_admin=user.role == ROLE_SUPER_ADMIN,
        is_deleted=is_deleted or user.deleted_at is not None,
    )


def _post_select(actor: Actor):
    return (
        select(
            FeedbackPost,
            User,
            _like_count_sq().label("like_count"),
            _reply_count_sq().label("reply_count"),
            _liked_sq(actor).label("liked_by_me"),
        )
        .select_from(FeedbackPost)
        .join(User, User.id == FeedbackPost.user_id)
    )


def _post_response(row, actor: Actor) -> FeedbackPostResponse:
    post, user, like_count, reply_count, liked = row
    return FeedbackPostResponse(
        id=post.id,
        seq=post.seq,
        release_id=post.release_id,
        category=post.category,
        body=post.body,
        status=post.status,
        edited_at=post.edited_at,
        created_at=post.created_at,
        updated_at=post.updated_at,
        author=_author(user, is_deleted=user.deleted_at is not None),
        like_count=int(like_count or 0),
        reply_count=int(reply_count or 0),
        liked_by_me=bool(liked),
    )


def _visible_conditions(release_id: str):
    return [
        FeedbackPost.release_id == release_id,
        FeedbackPost.deleted_at.is_(None),
    ]


def _status_conditions(status: str | None):
    if status in (None, "", "open"):
        return [FeedbackPost.status.in_(OPEN_STATUSES)]
    if status == "closed":
        return [FeedbackPost.status.in_(CLOSED_STATUSES)]
    if status == "all":
        return []
    if status not in STATUSES:
        raise FeedbackError(400, "invalid_status", "未知的状态筛选")
    return [FeedbackPost.status == status]


def _unread_map(session, actor: Actor) -> dict[str, int]:
    """Unread posts and replies-to-me, per release, since each board was seen."""
    user = session.get(User, actor.id)
    fallback = user.created_at if user is not None and user.created_at else utc_now()
    reads = {
        row.release_id: row.last_seen_at
        for row in session.scalars(
            select(FeedbackRead).where(FeedbackRead.user_id == actor.id)
        )
    }
    release_ids = list(session.scalars(select(AppRelease.id)))
    if not release_ids:
        return {}
    baselines = {rid: reads.get(rid, fallback) for rid in release_ids}
    baseline = case(baselines, value=FeedbackPost.release_id, else_=fallback)

    unread: dict[str, int] = {rid: 0 for rid in release_ids}
    post_rows = session.execute(
        select(FeedbackPost.release_id, func.count())
        .where(
            FeedbackPost.user_id != actor.id,
            FeedbackPost.deleted_at.is_(None),
            FeedbackPost.created_at > baseline,
        )
        .group_by(FeedbackPost.release_id)
    ).all()
    for release_id, count in post_rows:
        unread[release_id] = unread.get(release_id, 0) + int(count)

    reply_rows = session.execute(
        select(FeedbackPost.release_id, func.count())
        .select_from(FeedbackReply)
        .join(FeedbackPost, FeedbackPost.id == FeedbackReply.post_id)
        .where(
            FeedbackReply.user_id != actor.id,
            FeedbackReply.deleted_at.is_(None),
            FeedbackPost.deleted_at.is_(None),
            FeedbackPost.user_id == actor.id,
            FeedbackReply.created_at > case(
                baselines, value=FeedbackPost.release_id, else_=fallback
            ),
        )
        .group_by(FeedbackPost.release_id)
    ).all()
    for release_id, count in reply_rows:
        unread[release_id] = unread.get(release_id, 0) + int(count)
    return unread


def _release_summary(release: AppRelease, post_count: int, unread: int) -> AppReleaseSummary:
    return AppReleaseSummary(
        id=release.id,
        version=release.version,
        title=release.title,
        notes=release.notes or "",
        published_at=release.published_at,
        is_current=release.is_current,
        post_count=int(post_count or 0),
        unread_count=int(unread or 0),
    )


def _release_or_404(session, release_id: str) -> AppRelease:
    release = session.get(AppRelease, release_id)
    if release is None:
        raise FeedbackError(404, "release_not_found", "版本不存在")
    return release


def _post_or_404(session, post_id: str) -> FeedbackPost:
    # ``seq`` is the primary key; the public identifier is ``id``.
    post = session.scalar(select(FeedbackPost).where(FeedbackPost.id == post_id))
    if post is None or post.deleted_at is not None:
        raise FeedbackError(404, "post_not_found", "留言不存在")
    return post


def _visible_release(session, actor: Actor, release_id: str) -> AppRelease:
    """Regular members only see the board of the running version."""
    release = _release_or_404(session, release_id)
    if not actor.is_super_admin and not release.is_current:
        raise FeedbackError(403, "release_forbidden", "只能查看当前版本的留言板")
    return release


def _visible_post(session, actor: Actor, post_id: str) -> FeedbackPost:
    post = _post_or_404(session, post_id)
    release = session.get(AppRelease, post.release_id)
    if release is None or (not actor.is_super_admin and not release.is_current):
        # Hide other versions entirely rather than confirming that they exist.
        raise FeedbackError(404, "post_not_found", "留言不存在")
    return post


def _audit(
    session,
    actor: Actor,
    *,
    action: str,
    target_type: str,
    target_id: str,
    detail: dict,
) -> None:
    session.add(
        AuditEvent(
            id=uuid.uuid4().hex,
            actor_user_id=actor.id,
            actor_username=actor.username,
            action=action,
            target_type=target_type,
            target_id=target_id,
            detail_json=json.dumps(detail, ensure_ascii=False, sort_keys=True),
            created_at=utc_now(),
        )
    )


def _rate_limit(session, actor: Actor) -> None:
    since = utc_now() - RATE_LIMIT_WINDOW
    posts = session.scalar(
        select(func.count())
        .select_from(FeedbackPost)
        .where(FeedbackPost.user_id == actor.id, FeedbackPost.created_at > since)
    )
    replies = session.scalar(
        select(func.count())
        .select_from(FeedbackReply)
        .where(FeedbackReply.user_id == actor.id, FeedbackReply.created_at > since)
    )
    if int(posts or 0) + int(replies or 0) >= _rate_limit_max():
        raise FeedbackError(429, "rate_limited", "发言太频繁，请稍后再试")


# ---------------------------------------------------------------- releases


def list_releases(registry: Registry, actor: Actor) -> list[AppReleaseSummary]:
    with session_scope(registry) as session:
        statement = select(AppRelease)
        if not actor.is_super_admin:
            # Regular members get exactly one board: the running version.
            statement = statement.where(AppRelease.is_current.is_(True))
        releases = list(
            session.scalars(
                statement.order_by(
                    AppRelease.is_current.desc(), AppRelease.published_at.desc()
                )
            )
        )
        counts = dict(
            session.execute(
                select(FeedbackPost.release_id, func.count())
                .where(FeedbackPost.deleted_at.is_(None))
                .group_by(FeedbackPost.release_id)
            ).all()
        )
        unread = _unread_map(session, actor)
        return [
            _release_summary(release, counts.get(release.id, 0), unread.get(release.id, 0))
            for release in releases
        ]


def current_release(registry: Registry) -> AppReleaseSummary | None:
    with session_scope(registry) as session:
        release = session.scalar(
            select(AppRelease).order_by(
                AppRelease.is_current.desc(), AppRelease.published_at.desc()
            )
        )
        if release is None:
            return None
        count = session.scalar(
            select(func.count())
            .select_from(FeedbackPost)
            .where(
                FeedbackPost.release_id == release.id,
                FeedbackPost.deleted_at.is_(None),
            )
        )
        return _release_summary(release, count or 0, 0)


def board(
    registry: Registry,
    actor: Actor,
    release_id: str,
    *,
    sort: str = "new",
    category: str | None = None,
    status: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> FeedbackBoardResponse:
    if sort not in ("new", "top"):
        raise FeedbackError(400, "invalid_sort", "未知的排序方式")
    if category is not None and category not in CATEGORIES:
        raise FeedbackError(400, "invalid_category", "未知的留言类别")

    with session_scope(registry) as session:
        release = _visible_release(session, actor, release_id)
        conditions = _visible_conditions(release_id)
        if category is not None:
            conditions.append(FeedbackPost.category == category)
        conditions.extend(_status_conditions(status))

        pinned_ids: list[str] = []
        pinned: list[FeedbackPostResponse] = []
        # Pinning is the default view's rule. Once the reader filters by a
        # category or a closed status, a mixed-in "top 3" would contradict the
        # filter, so the pinned block only appears on the unfiltered board.
        show_pinned = sort == "new" and category is None and status in (None, "", "open")
        if show_pinned:
            like_sq = _like_count_sq()
            pinned_conditions = _visible_conditions(release_id) + [
                FeedbackPost.status.in_(OPEN_STATUSES),
                like_sq >= 1,
            ]
            pinned_rows = session.execute(
                _post_select(actor)
                .where(*pinned_conditions)
                .order_by(like_sq.desc(), FeedbackPost.created_at.asc())
                .limit(PINNED_LIMIT)
            ).all()
            pinned = [_post_response(row, actor) for row in pinned_rows]
            pinned_ids = [item.id for item in pinned]

        list_conditions = list(conditions)
        if pinned_ids:
            list_conditions.append(FeedbackPost.id.notin_(pinned_ids))

        like_sq = _like_count_sq()
        statement = _post_select(actor).where(*list_conditions)
        if sort == "top":
            statement = statement.order_by(like_sq.desc(), FeedbackPost.created_at.desc())
        else:
            statement = statement.order_by(
                FeedbackPost.created_at.desc(), FeedbackPost.seq.desc()
            )
        rows = session.execute(statement.limit(limit).offset(offset)).all()
        items = [_post_response(row, actor) for row in rows]

        total = session.scalar(
            select(func.count())
            .select_from(FeedbackPost)
            .where(*list_conditions)
        ) or 0

        visible = _visible_conditions(release_id)
        category_counts = {name: 0 for name in CATEGORIES}
        for name, count in session.execute(
            select(FeedbackPost.category, func.count())
            .where(*visible)
            .group_by(FeedbackPost.category)
        ).all():
            category_counts[name] = int(count)
        status_counts = {name: 0 for name in STATUSES}
        for name, count in session.execute(
            select(FeedbackPost.status, func.count())
            .where(*visible)
            .group_by(FeedbackPost.status)
        ).all():
            status_counts[name] = int(count)

        unread = _unread_map(session, actor)
        post_count = sum(category_counts.values())
        return FeedbackBoardResponse(
            release=_release_summary(release, post_count, unread.get(release.id, 0)),
            pinned=pinned,
            items=items,
            total=int(total),
            counts={"category": category_counts, "status": status_counts},
        )


def create_release(
    registry: Registry,
    actor: Actor,
    *,
    version: str,
    title: str | None,
    notes: str,
) -> AppReleaseSummary:
    if not actor.is_super_admin:
        raise FeedbackError(403, "forbidden", "仅超级管理员可执行该操作")
    with session_scope(registry) as session:
        exists = session.scalar(select(AppRelease).where(AppRelease.version == version))
        if exists is not None:
            raise FeedbackError(409, "release_exists", "该版本已存在")
        release = AppRelease(
            id=f"rel-{uuid.uuid4().hex[:16]}",
            version=version,
            title=(title or f"{version} 版本").strip()[:200],
            notes=notes or "",
            published_at=utc_now(),
            is_current=False,
        )
        session.add(release)
        session.flush()
        _audit(
            session,
            actor,
            action="feedback.release.created",
            target_type="app_release",
            target_id=release.id,
            detail={"version": version},
        )
        return _release_summary(release, 0, 0)


def update_release(
    registry: Registry,
    actor: Actor,
    release_id: str,
    *,
    title: str | None,
    notes: str | None,
) -> AppReleaseSummary:
    if not actor.is_super_admin:
        raise FeedbackError(403, "forbidden", "仅超级管理员可执行该操作")
    with session_scope(registry) as session:
        release = _release_or_404(session, release_id)
        if title is not None:
            release.title = title.strip()[:200]
        if notes is not None:
            release.notes = notes
        count = session.scalar(
            select(func.count())
            .select_from(FeedbackPost)
            .where(
                FeedbackPost.release_id == release.id,
                FeedbackPost.deleted_at.is_(None),
            )
        )
        _audit(
            session,
            actor,
            action="feedback.release.updated",
            target_type="app_release",
            target_id=release.id,
            detail={},
        )
        return _release_summary(release, count or 0, 0)


# ---------------------------------------------------------------- posts


def create_post(
    registry: Registry,
    actor: Actor,
    release_id: str,
    *,
    category: str,
    body: str,
) -> FeedbackPostResponse:
    with session_scope(registry) as session:
        _visible_release(session, actor, release_id)
        _rate_limit(session, actor)
        post = FeedbackPost(
            id=uuid.uuid4().hex,
            release_id=release_id,
            user_id=actor.id,
            category=category,
            body=body,
            status=STATUS_OPEN,
            created_at=utc_now(),
            updated_at=utc_now(),
        )
        session.add(post)
        session.flush()
        user = session.get(User, actor.id)
        return FeedbackPostResponse(
            id=post.id,
            seq=post.seq,
            release_id=post.release_id,
            category=post.category,
            body=post.body,
            status=post.status,
            created_at=post.created_at,
            updated_at=post.updated_at,
            author=_author(user),
        )


def post_detail(
    registry: Registry, actor: Actor, post_id: str
) -> FeedbackPostDetailResponse:
    with session_scope(registry) as session:
        post = _visible_post(session, actor, post_id)
        row = session.execute(_post_select(actor).where(FeedbackPost.id == post_id)).first()
        if row is None:
            raise FeedbackError(404, "post_not_found", "留言不存在")
        replies = []
        reply_rows = session.execute(
            select(FeedbackReply, User)
            .join(User, User.id == FeedbackReply.user_id)
            .where(
                FeedbackReply.post_id == post_id,
                FeedbackReply.deleted_at.is_(None),
            )
            .order_by(FeedbackReply.created_at.asc())
        ).all()
        for reply, user in reply_rows:
            replies.append(
                FeedbackReplyResponse(
                    id=reply.id,
                    post_id=reply.post_id,
                    body=reply.body,
                    created_at=reply.created_at,
                    author=_author(user, is_deleted=user.deleted_at is not None),
                )
            )

        events: list[FeedbackEventResponse] = [
            FeedbackEventResponse(
                kind="created", at=post.created_at, actor_name=row[1].display_name
            )
        ]
        if post.edited_at is not None:
            events.append(
                FeedbackEventResponse(
                    kind="edited", at=post.edited_at, actor_name=row[1].display_name
                )
            )
        audit_rows = list(
            session.scalars(
                select(AuditEvent)
                .where(
                    AuditEvent.target_type == "feedback_post",
                    AuditEvent.target_id == post_id,
                )
                .order_by(AuditEvent.created_at.asc())
            )
        )
        for event in audit_rows:
            detail = {}
            try:
                detail = json.loads(event.detail_json or "{}")
            except ValueError:
                detail = {}
            if event.action == "feedback.status":
                events.append(
                    FeedbackEventResponse(
                        kind="status",
                        at=event.created_at,
                        actor_name=event.actor_username,
                        from_status=detail.get("from"),
                        to_status=detail.get("to"),
                    )
                )
        events.sort(key=lambda item: item.at)
        return FeedbackPostDetailResponse(
            post=_post_response(row, actor), replies=replies, events=events
        )


def update_post(
    registry: Registry,
    actor: Actor,
    post_id: str,
    *,
    body: str | None,
    status: str | None,
) -> FeedbackPostResponse:
    with session_scope(registry) as session:
        post = _visible_post(session, actor, post_id)
        if body is not None:
            if post.user_id != actor.id:
                raise FeedbackError(403, "forbidden", "只能修改自己的留言")
            post.body = body
            post.edited_at = utc_now()
        if status is not None:
            if not actor.is_super_admin:
                raise FeedbackError(403, "forbidden", "仅超级管理员可修改状态")
            if status == post.status:
                pass
            else:
                _audit(
                    session,
                    actor,
                    action="feedback.status",
                    target_type="feedback_post",
                    target_id=post.id,
                    detail={"from": post.status, "to": status},
                )
                post.status = status
        session.flush()
        row = session.execute(
            _post_select(actor).where(FeedbackPost.id == post_id)
        ).first()
        if row is None:
            raise FeedbackError(404, "post_not_found", "留言不存在")
        return _post_response(row, actor)


def delete_post(registry: Registry, actor: Actor, post_id: str) -> None:
    with session_scope(registry) as session:
        post = _visible_post(session, actor, post_id)
        if post.user_id != actor.id and not actor.is_super_admin:
            raise FeedbackError(403, "forbidden", "只能删除自己的留言")
        now = utc_now()
        post.deleted_at = now
        for reply in session.scalars(
            select(FeedbackReply).where(
                FeedbackReply.post_id == post_id, FeedbackReply.deleted_at.is_(None)
            )
        ):
            reply.deleted_at = now
        if post.user_id != actor.id:
            _audit(
                session,
                actor,
                action="feedback.deleted",
                target_type="feedback_post",
                target_id=post.id,
                detail={"seq": post.seq},
            )


def add_reply(
    registry: Registry, actor: Actor, post_id: str, *, body: str
) -> FeedbackReplyResponse:
    with session_scope(registry) as session:
        post = _visible_post(session, actor, post_id)
        _rate_limit(session, actor)
        reply = FeedbackReply(
            id=uuid.uuid4().hex,
            post_id=post.id,
            user_id=actor.id,
            body=body,
            created_at=utc_now(),
        )
        session.add(reply)
        session.flush()
        user = session.get(User, actor.id)
        return FeedbackReplyResponse(
            id=reply.id,
            post_id=reply.post_id,
            body=reply.body,
            created_at=reply.created_at,
            author=_author(user),
        )


def delete_reply(registry: Registry, actor: Actor, reply_id: str) -> None:
    with session_scope(registry) as session:
        reply = session.get(FeedbackReply, reply_id)
        if reply is None or reply.deleted_at is not None:
            raise FeedbackError(404, "reply_not_found", "回复不存在")
        # ``FeedbackPost`` is keyed by ``seq``; the reply points at the public
        # string id, so a primary-key lookup would silently miss.
        post = session.scalar(select(FeedbackPost).where(FeedbackPost.id == reply.post_id))
        if post is not None:
            release = session.get(AppRelease, post.release_id)
            if release is None or (not actor.is_super_admin and not release.is_current):
                raise FeedbackError(404, "reply_not_found", "回复不存在")
        if reply.user_id != actor.id and not actor.is_super_admin:
            raise FeedbackError(403, "forbidden", "只能删除自己的回复")
        reply.deleted_at = utc_now()


# ---------------------------------------------------------------- votes / seen


def vote(
    registry: Registry, actor: Actor, post_id: str, *, liked: bool
) -> tuple[int, bool]:
    with session_scope(registry) as session:
        _visible_post(session, actor, post_id)
        existing = session.get(FeedbackVote, (actor.id, TARGET_POST, post_id))
        if liked and existing is None:
            session.add(
                FeedbackVote(
                    user_id=actor.id,
                    target_type=TARGET_POST,
                    target_id=post_id,
                    created_at=utc_now(),
                )
            )
            try:
                session.flush()
            except IntegrityError:
                # A concurrent vote already won the unique-key race; the
                # intent (liked == True) is already satisfied.
                session.rollback()
        elif not liked and existing is not None:
            session.delete(existing)
            session.flush()
        count = session.scalar(
            select(func.count())
            .select_from(FeedbackVote)
            .where(
                FeedbackVote.target_type == TARGET_POST,
                FeedbackVote.target_id == post_id,
            )
        )
        return int(count or 0), liked


def mark_seen(registry: Registry, actor: Actor, release_id: str) -> None:
    with session_scope(registry) as session:
        _visible_release(session, actor, release_id)
        read = session.get(FeedbackRead, (actor.id, release_id))
        now = utc_now()
        if read is None:
            session.add(
                FeedbackRead(user_id=actor.id, release_id=release_id, last_seen_at=now)
            )
        else:
            read.last_seen_at = now


def unread_totals(registry: Registry, actor: Actor) -> tuple[int, dict[str, int]]:
    with session_scope(registry) as session:
        unread = _unread_map(session, actor)
        if not actor.is_super_admin:
            visible = set(
                session.scalars(
                    select(AppRelease.id).where(AppRelease.is_current.is_(True))
                )
            )
            unread = {rid: value for rid, value in unread.items() if rid in visible}
        return sum(unread.values()), unread


def overview_feedback(registry: Registry, actor: Actor) -> dict:
    """Compact feedback block for ``/api/workspace-overview``.

    The shell needs only the current board and a badge number, so this avoids
    returning every release's full summary on the home page request.
    """
    releases = list_releases(registry, actor)
    if not releases:
        return {"current_release": None, "unread": 0, "releases": 0}
    current = next((item for item in releases if item.is_current), releases[0])
    return {
        "current_release": {
            "id": current.id,
            "version": current.version,
            "title": current.title,
        },
        "unread": sum(item.unread_count for item in releases),
        "releases": len(releases),
    }
