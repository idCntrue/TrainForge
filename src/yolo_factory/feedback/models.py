from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, DateTime, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from yolo_factory.registry.models import Base, TimestampMixin, utc_now

CATEGORY_FEEDBACK = "feedback"
CATEGORY_BUG = "bug"
CATEGORY_FEATURE = "feature"
CATEGORIES = (CATEGORY_FEEDBACK, CATEGORY_BUG, CATEGORY_FEATURE)

STATUS_OPEN = "open"
STATUS_PLANNED = "planned"
STATUS_DOING = "doing"
STATUS_DONE = "done"
STATUS_DECLINED = "declined"
STATUSES = (STATUS_OPEN, STATUS_PLANNED, STATUS_DOING, STATUS_DONE, STATUS_DECLINED)
OPEN_STATUSES = (STATUS_OPEN, STATUS_PLANNED, STATUS_DOING)
CLOSED_STATUSES = (STATUS_DONE, STATUS_DECLINED)

TARGET_POST = "post"
TARGET_REPLY = "reply"

PINNED_LIMIT = 3


class AppRelease(Base, TimestampMixin):
    """One comment board per published platform version."""

    __tablename__ = "app_releases"
    __table_args__ = (Index("ix_app_releases_published", "published_at"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    version: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    notes: Mapped[str] = mapped_column(Text, nullable=False, default="")
    published_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )
    is_current: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)


class FeedbackPost(Base, TimestampMixin):
    __tablename__ = "feedback_posts"
    __table_args__ = (
        Index("ix_feedback_posts_release", "release_id", "created_at"),
        Index("ix_feedback_posts_user", "user_id"),
        {"sqlite_autoincrement": True},
    )

    # ``seq`` is the human-facing #number. It is the primary key so SQLite
    # allocates it atomically; it is never reused, even after soft deletes.
    seq: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    release_id: Mapped[str] = mapped_column(
        ForeignKey("app_releases.id", ondelete="CASCADE"), nullable=False
    )
    user_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    category: Mapped[str] = mapped_column(String(16), nullable=False)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default=STATUS_OPEN)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    edited_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )


class FeedbackReply(Base, TimestampMixin):
    __tablename__ = "feedback_replies"
    __table_args__ = (Index("ix_feedback_replies_post", "post_id", "created_at"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    post_id: Mapped[str] = mapped_column(
        ForeignKey("feedback_posts.id", ondelete="CASCADE"), nullable=False
    )
    user_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    body: Mapped[str] = mapped_column(Text, nullable=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class FeedbackVote(Base):
    __tablename__ = "feedback_votes"
    __table_args__ = (
        Index("ix_feedback_votes_target", "target_type", "target_id"),
    )

    user_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    target_type: Mapped[str] = mapped_column(String(8), primary_key=True)
    target_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )


class FeedbackRead(Base):
    __tablename__ = "feedback_reads"

    user_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    release_id: Mapped[str] = mapped_column(
        ForeignKey("app_releases.id", ondelete="CASCADE"), primary_key=True
    )
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
