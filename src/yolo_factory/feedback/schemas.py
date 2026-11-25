from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from pydantic import BaseModel, Field, field_validator

from yolo_factory.feedback.models import CATEGORIES, STATUSES

POST_BODY_MAX = 2000
REPLY_BODY_MAX = 1000


@dataclass(frozen=True)
class Actor:
    """Who is acting on the board. Mirrors the subset of the user we need."""

    id: str
    username: str
    display_name: str
    is_super_admin: bool


class FeedbackAuthorResponse(BaseModel):
    id: str
    display_name: str
    is_admin: bool = False
    is_deleted: bool = False


class AppReleaseSummary(BaseModel):
    id: str
    version: str
    title: str
    notes: str = ""
    published_at: datetime
    is_current: bool
    post_count: int = 0
    unread_count: int = 0


class FeedbackReplyResponse(BaseModel):
    id: str
    post_id: str
    body: str
    created_at: datetime
    author: FeedbackAuthorResponse


class FeedbackEventResponse(BaseModel):
    kind: str
    at: datetime
    actor_name: str | None = None
    from_status: str | None = None
    to_status: str | None = None


class FeedbackPostResponse(BaseModel):
    id: str
    seq: int
    release_id: str
    category: str
    body: str
    status: str
    edited_at: datetime | None = None
    created_at: datetime
    updated_at: datetime
    author: FeedbackAuthorResponse
    like_count: int = 0
    reply_count: int = 0
    liked_by_me: bool = False


class FeedbackPostDetailResponse(BaseModel):
    post: FeedbackPostResponse
    replies: list[FeedbackReplyResponse] = Field(default_factory=list)
    events: list[FeedbackEventResponse] = Field(default_factory=list)


class FeedbackBoardResponse(BaseModel):
    release: AppReleaseSummary
    pinned: list[FeedbackPostResponse] = Field(default_factory=list)
    items: list[FeedbackPostResponse] = Field(default_factory=list)
    total: int = 0
    counts: dict[str, dict[str, int]] = Field(default_factory=dict)


class FeedbackPostCreate(BaseModel):
    category: str = "feedback"
    body: str = Field(min_length=1, max_length=POST_BODY_MAX)

    @field_validator("category")
    @classmethod
    def _category(cls, value: str) -> str:
        if value not in CATEGORIES:
            raise ValueError("category must be one of: " + ", ".join(CATEGORIES))
        return value

    @field_validator("body")
    @classmethod
    def _body(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("body must not be blank")
        return cleaned


class FeedbackPostUpdate(BaseModel):
    body: str | None = Field(default=None, min_length=1, max_length=POST_BODY_MAX)
    status: str | None = None

    @field_validator("status")
    @classmethod
    def _status(cls, value: str | None) -> str | None:
        if value is not None and value not in STATUSES:
            raise ValueError("status must be one of: " + ", ".join(STATUSES))
        return value

    @field_validator("body")
    @classmethod
    def _body(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("body must not be blank")
        return cleaned


class FeedbackReplyCreate(BaseModel):
    body: str = Field(min_length=1, max_length=REPLY_BODY_MAX)

    @field_validator("body")
    @classmethod
    def _body(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("body must not be blank")
        return cleaned


class FeedbackSeenRequest(BaseModel):
    release_id: str


class FeedbackVoteResponse(BaseModel):
    post_id: str
    like_count: int
    liked: bool


class AppReleaseCreate(BaseModel):
    version: str = Field(min_length=1, max_length=64)
    title: str | None = Field(default=None, max_length=200)
    notes: str = Field(default="", max_length=20000)

    @field_validator("version")
    @classmethod
    def _version(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("version must not be blank")
        if any(ch.isspace() for ch in cleaned):
            raise ValueError("version must not contain whitespace")
        return cleaned


class AppReleaseUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    notes: str | None = Field(default=None, max_length=20000)
