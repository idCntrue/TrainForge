from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class PasswordChangeRequest(BaseModel):
    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=8, max_length=128)


class UserResponse(BaseModel):
    id: str
    username: str
    display_name: str
    role: str
    status: str
    must_change_password: bool
    last_login_at: datetime | None = None
    last_login_ip: str | None = None
    locked_until: datetime | None = None
    created_at: datetime | None = None


class SessionResponse(BaseModel):
    ip: str | None = None
    user_agent: str | None = None
    created_at: datetime
    expires_at: datetime


class LoginResponse(BaseModel):
    user: UserResponse
    session: SessionResponse


class CurrentUserResponse(BaseModel):
    user: UserResponse
    session: SessionResponse


class UserCreateRequest(BaseModel):
    username: str = Field(min_length=3, max_length=32)
    display_name: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=8, max_length=128)


class UserUpdateRequest(BaseModel):
    display_name: str | None = Field(default=None, min_length=1, max_length=120)
    status: Literal["active", "disabled"] | None = None


class UserPageResponse(BaseModel):
    items: list[UserResponse]
    total: int
    page: int
    page_size: int


class PasswordResetResponse(BaseModel):
    temporary_password: str
    must_change_password: bool = True


class AuditEventResponse(BaseModel):
    id: str
    actor_username: str | None = None
    action: str
    target_type: str | None = None
    target_id: str | None = None
    detail: dict
    ip: str | None = None
    created_at: datetime | None = None


class AuditEventPageResponse(BaseModel):
    items: list[AuditEventResponse]
    total: int
    page: int
    page_size: int
