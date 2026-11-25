from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from yolo_factory.registry.models import Base, utc_now


class AiConnection(Base):
    """One OpenAI-compatible endpoint owned by exactly one user.

    Rows are private: every query filters on ``user_id`` and there is no
    administrative list-all path, so a super admin cannot read another
    person's endpoint or key.
    """

    __tablename__ = "ai_connections"
    __table_args__ = (
        Index("ix_ai_connections_user", "user_id"),
        Index("ix_ai_connections_user_updated", "user_id", "updated_at"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), nullable=False)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    base_url: Mapped[str] = mapped_column(Text, nullable=False)
    api_key_ciphertext: Mapped[str] = mapped_column(Text, nullable=False)
    api_key_last4: Mapped[str] = mapped_column(String(8), nullable=False, default="")
    # Wire protocol: openai_chat | openai_responses | anthropic_messages.
    api_style: Mapped[str] = mapped_column(
        String(32), nullable=False, default="openai_chat"
    )
    # Blank means "use the protocol default" (Authorization: Bearer / x-api-key).
    auth_header: Mapped[str | None] = mapped_column(String(64))
    auth_prefix: Mapped[str | None] = mapped_column(String(64))
    default_model: Mapped[str | None] = mapped_column(String(200))
    models_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    # Per-check results of the last real capability probe, keyed text/vision.
    capabilities_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    # 0 means "no per-connection cap"; the user-level default still applies.
    daily_call_limit: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    currency: Mapped[str] = mapped_column(String(8), nullable=False, default="CNY")
    input_price_per_million: Mapped[float | None] = mapped_column(Float)
    output_price_per_million: Mapped[float | None] = mapped_column(Float)
    last_test_status: Mapped[str | None] = mapped_column(String(16))
    last_test_message: Mapped[str | None] = mapped_column(Text)
    last_test_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_test_latency_ms: Mapped[int | None] = mapped_column(Integer)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )


class AiFrameReview(Base):
    """One AI review of an annotation frame.

    Read-only by design: the model's findings are advice, never automatic edits.
    Rows are private to the user who asked for the review.
    """

    __tablename__ = "ai_frame_reviews"
    __table_args__ = (
        Index("ix_ai_frame_reviews_user_frame", "user_id", "frame_id"),
        Index("ix_ai_frame_reviews_frame_created", "frame_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), nullable=False)
    frame_id: Mapped[str] = mapped_column(String(128), nullable=False)
    task_id: Mapped[str] = mapped_column(String(128), nullable=False)
    connection_id: Mapped[str] = mapped_column(String(64), nullable=False)
    connection_name: Mapped[str] = mapped_column(String(120), nullable=False)
    model: Mapped[str] = mapped_column(String(200), nullable=False)
    level: Mapped[str | None] = mapped_column(String(32))
    verdict: Mapped[str] = mapped_column(String(16), nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    findings_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    dropped_json: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    shape_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    prompt_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    estimated_cost: Mapped[float | None] = mapped_column(Float)
    currency: Mapped[str] = mapped_column(String(8), nullable=False, default="CNY")
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )


class AiUsageEvent(Base):
    """One billable call made through a user's connection.

    Written only by server-side features that actually call the provider, so
    the numbers stay verifiable. Rows are grouped per user and never exposed to
    another account.
    """

    __tablename__ = "ai_usage_events"
    __table_args__ = (
        Index("ix_ai_usage_user_created", "user_id", "created_at"),
        Index("ix_ai_usage_connection_created", "connection_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), nullable=False)
    connection_id: Mapped[str] = mapped_column(String(64), nullable=False)
    connection_name: Mapped[str] = mapped_column(String(120), nullable=False)
    model: Mapped[str] = mapped_column(String(200), nullable=False)
    purpose: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(64))
    prompt_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    estimated_cost: Mapped[float | None] = mapped_column(Float)
    currency: Mapped[str] = mapped_column(String(8), nullable=False, default="CNY")
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    frame_id: Mapped[str | None] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
