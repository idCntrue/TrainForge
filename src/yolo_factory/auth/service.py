from __future__ import annotations

import hashlib
import json
import os
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError

from yolo_factory.auth.models import (
    ROLE_MEMBER,
    ROLE_SUPER_ADMIN,
    STATUS_ACTIVE,
    STATUS_DISABLED,
    AuditEvent,
    LoginAttempt,
    User,
    UserSession,
)
from yolo_factory.auth.passwords import (
    PasswordPolicyError,
    generate_temporary_password,
    hash_password,
    validate_password_policy,
    validate_username,
    verify_password_or_dummy,
)
from yolo_factory.registry.database import Registry, session_scope

COOKIE_NAME_DEFAULT = "tf_session"

LOGIN_WINDOW_MINUTES = 15
FAILURES_PER_LOGIN_WINDOW = 5
FAILURES_PER_IP_WINDOW = 20
ACCOUNT_LOCK_THRESHOLD = 10
LOCK_MINUTES = 15
LAST_SEEN_WRITE_INTERVAL_SECONDS = 60
SESSION_RETENTION_DAYS = 7
LOGIN_ATTEMPT_RETENTION_DAYS = 30
AUDIT_RETENTION_DAYS = 180


class AuthError(Exception):
    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        retry_after: int | None = None,
        extra: dict | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.retry_after = retry_after
        self.extra = extra or {}


@dataclass(frozen=True)
class AuthSettings:
    cookie_name: str = COOKIE_NAME_DEFAULT
    refresh_cookie_name: str = "tf_refresh"
    cookie_secure: bool = False
    access_seconds: int = 30 * 60
    refresh_seconds: int = 7 * 24 * 60 * 60
    absolute_seconds: int = 30 * 24 * 60 * 60
    refresh_grace_seconds: int = 60
    # Applies to the bootstrap super admin only (via YOLO_FACTORY_ADMIN_PASSWORD);
    # users created or reset by an admin always have to change their password.
    force_password_change: bool = False
    lock_minutes: int = LOCK_MINUTES
    login_window_minutes: int = LOGIN_WINDOW_MINUTES
    failures_per_login_window: int = FAILURES_PER_LOGIN_WINDOW
    failures_per_ip_window: int = FAILURES_PER_IP_WINDOW
    account_lock_threshold: int = ACCOUNT_LOCK_THRESHOLD

    @classmethod
    def from_environment(cls, environment: os._Environ | dict | None = None) -> "AuthSettings":
        env = environment if environment is not None else os.environ
        access_minutes = _env_int(env, "AUTH_ACCESS_TOKEN_MINUTES", 30)
        refresh_days = _env_int(env, "AUTH_REFRESH_TOKEN_DAYS", 7)
        absolute_days = _env_int(env, "AUTH_SESSION_ABSOLUTE_DAYS", 30)
        return cls(
            cookie_name=(env.get("AUTH_COOKIE_NAME") or COOKIE_NAME_DEFAULT).strip(),
            refresh_cookie_name=(
                env.get("AUTH_REFRESH_COOKIE_NAME") or "tf_refresh"
            ).strip(),
            cookie_secure=_env_flag(env, "AUTH_COOKIE_SECURE", False),
            access_seconds=max(60, min(access_minutes, 240) * 60),
            refresh_seconds=max(3600, min(refresh_days, 30) * 24 * 3600),
            absolute_seconds=max(3600, min(absolute_days, 90) * 24 * 3600),
            refresh_grace_seconds=max(
                0, min(_env_int(env, "AUTH_REFRESH_GRACE_SECONDS", 60), 300)
            ),
            force_password_change=_env_flag(env, "AUTH_FORCE_PASSWORD_CHANGE", False),
            lock_minutes=max(1, _env_int(env, "AUTH_LOCK_MINUTES", LOCK_MINUTES)),
            login_window_minutes=max(
                1, _env_int(env, "AUTH_LOGIN_WINDOW_MINUTES", LOGIN_WINDOW_MINUTES)
            ),
            failures_per_login_window=max(
                1,
                _env_int(env, "AUTH_FAILURES_PER_LOGIN_WINDOW", FAILURES_PER_LOGIN_WINDOW),
            ),
            failures_per_ip_window=max(
                1, _env_int(env, "AUTH_FAILURES_PER_IP_WINDOW", FAILURES_PER_IP_WINDOW)
            ),
            account_lock_threshold=max(
                1, _env_int(env, "AUTH_ACCOUNT_LOCK_THRESHOLD", ACCOUNT_LOCK_THRESHOLD)
            ),
        )


@dataclass(frozen=True)
class UserView:
    id: str
    username: str
    display_name: str
    role: str
    status: str
    must_change_password: bool
    last_login_at: datetime | None
    last_login_ip: str | None
    locked_until: datetime | None
    password_changed_at: datetime | None
    created_at: datetime | None
    deleted_at: datetime | None

    @property
    def is_super_admin(self) -> bool:
        return self.role == ROLE_SUPER_ADMIN


@dataclass(frozen=True)
class SessionContext:
    session_id: str
    user: UserView
    ip: str | None
    user_agent: str | None
    created_at: datetime
    expires_at: datetime


def _env_int(environment, key: str, default: int) -> int:
    raw = environment.get(key)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return int(str(raw).strip())
    except ValueError:
        return default


def _env_flag(environment, key: str, default: bool) -> bool:
    raw = environment.get(key)
    if raw is None or str(raw).strip() == "":
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def _token_hash(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _view(user: User) -> UserView:
    return UserView(
        id=user.id,
        username=user.username,
        display_name=user.display_name,
        role=user.role,
        status=user.status,
        must_change_password=bool(user.must_change_password),
        last_login_at=as_utc(user.last_login_at),
        last_login_ip=user.last_login_ip,
        locked_until=as_utc(user.locked_until),
        password_changed_at=as_utc(user.password_changed_at),
        created_at=as_utc(user.created_at),
        deleted_at=as_utc(user.deleted_at),
    )


class AuthService:
    def __init__(self, registry: Registry, settings: AuthSettings | None = None) -> None:
        self._registry = registry
        self.settings = settings or AuthSettings.from_environment()

    # ------------------------------------------------------------------ login

    def login(
        self,
        username: str,
        password: str,
        *,
        ip: str | None,
        user_agent: str | None,
    ) -> tuple[UserView, str, str]:
        normalized = (username or "").strip()
        if not normalized or not password:
            raise AuthError(401, "invalid_credentials", "用户名或密码错误")
        now = datetime.now(timezone.utc)
        self._enforce_rate_limit(normalized, ip, now)

        error: AuthError | None = None
        result: tuple[UserView, str, str] | None = None
        with session_scope(self._registry) as session:
            user = session.scalar(
                select(User).where(func.lower(User.username) == normalized.lower())
            )
            if user is not None and user.deleted_at is not None:
                user = None

            if user is not None and as_utc(user.locked_until) is not None and as_utc(user.locked_until) > now:  # type: ignore[operator]
                remaining = int((as_utc(user.locked_until) - now).total_seconds() // 60) + 1  # type: ignore[operator]
                self._record_attempt(session, normalized, ip, success=False)
                self._audit(
                    session,
                    actor=None,
                    action="auth.login.locked",
                    target_type="user",
                    target_id=user.id,
                    detail={"username": user.username},
                    ip=ip,
                    user_agent=user_agent,
                )
                error = AuthError(
                    429,
                    "too_many_attempts",
                    f"账号已锁定，请 {remaining} 分钟后重试",
                    retry_after=remaining * 60,
                )
            elif user is not None and user.status != STATUS_ACTIVE:
                self._record_attempt(session, normalized, ip, success=False)
                self._audit(
                    session,
                    actor=None,
                    action="auth.login.failed",
                    target_type="user",
                    target_id=user.id,
                    detail={"username": user.username, "reason": "account_disabled"},
                    ip=ip,
                    user_agent=user_agent,
                )
                # Same message and timing as a wrong password.
                verify_password_or_dummy(user.password_hash, password)
                error = AuthError(401, "invalid_credentials", "用户名或密码错误")
            else:
                stored = user.password_hash if user is not None else None
                valid = verify_password_or_dummy(stored, password)
                if not valid or user is None:
                    self._record_attempt(session, normalized, ip, success=False)
                    if user is not None:
                        user.failed_login_count = (user.failed_login_count or 0) + 1
                        if user.failed_login_count >= self.settings.account_lock_threshold:
                            user.locked_until = now + timedelta(minutes=self.settings.lock_minutes)
                        self._audit(
                            session,
                            actor=None,
                            action="auth.login.failed",
                            target_type="user",
                            target_id=user.id,
                            detail={"username": user.username},
                            ip=ip,
                            user_agent=user_agent,
                        )
                    else:
                        self._audit(
                            session,
                            actor=None,
                            action="auth.login.failed",
                            target_type="user",
                            target_id=None,
                            detail={"username": normalized, "reason": "unknown_user"},
                            ip=ip,
                            user_agent=user_agent,
                        )
                    error = AuthError(401, "invalid_credentials", "用户名或密码错误")
                else:
                    assert user is not None
                    self._record_attempt(session, normalized, ip, success=True)
                    replaced = self._revoke_sessions(
                        session,
                        user.id,
                        now,
                        reason="replaced_by_login",
                        replaced_by_ip=ip,
                    )
                    access_token = secrets.token_urlsafe(32)
                    refresh_token = secrets.token_urlsafe(48)
                    session.add(
                        UserSession(
                            id=uuid.uuid4().hex,
                            user_id=user.id,
                            token_hash=_token_hash(access_token),
                            refresh_token_hash=_token_hash(refresh_token),
                            ip=ip,
                            user_agent=(user_agent or "")[:255] or None,
                            created_at=now,
                            last_seen_at=now,
                            expires_at=now
                            + timedelta(seconds=self.settings.access_seconds),
                            refresh_expires_at=now
                            + timedelta(seconds=self.settings.refresh_seconds),
                        )
                    )
                    user.failed_login_count = 0
                    user.locked_until = None
                    user.last_login_at = now
                    user.last_login_ip = ip
                    self._audit(
                        session,
                        actor=_view(user),
                        action="auth.login.success",
                        target_type="user",
                        target_id=user.id,
                        detail={"username": user.username, "replaced_sessions": replaced},
                        ip=ip,
                        user_agent=user_agent,
                    )
                    result = (_view(user), access_token, refresh_token)

        if error is not None:
            raise error
        assert result is not None
        return result

    def resolve(self, raw_token: str | None) -> SessionContext:
        if not raw_token:
            raise AuthError(401, "unauthenticated", "请先登录")
        token_hash = _token_hash(raw_token)
        now = datetime.now(timezone.utc)
        error: AuthError | None = None
        context: SessionContext | None = None
        with session_scope(self._registry) as session:
            row = session.execute(
                select(UserSession, User)
                .join(User, User.id == UserSession.user_id)
                .where(UserSession.token_hash == token_hash)
            ).first()
            if row is None:
                error = AuthError(401, "unauthenticated", "登录已失效，请重新登录")
            else:
                record, user = row
                revoked_at = as_utc(record.revoked_at)
                expires_at = as_utc(record.expires_at)
                created_at = as_utc(record.created_at) or now
                if revoked_at is not None:
                    error = AuthError(
                        401,
                        "session_revoked",
                        "账号已在其他位置登录，当前会话已退出",
                        extra={
                            "reason": record.revoked_reason or "revoked",
                            "replaced_by_ip": record.replaced_by_ip,
                        },
                    )
                elif user.deleted_at is not None or user.status != STATUS_ACTIVE:
                    record.revoked_at = now
                    record.revoked_reason = "account_disabled"
                    error = AuthError(401, "account_disabled", "账号已被禁用")
                elif expires_at is None or expires_at <= now:
                    refresh_expires_at = as_utc(record.refresh_expires_at)
                    if refresh_expires_at is not None and refresh_expires_at > now:
                        # Access token aged out; the client should call
                        # /api/auth/refresh instead of sending the user back to
                        # the login page.
                        error = AuthError(
                            401, "access_expired", "登录凭证已过期，正在自动续期"
                        )
                    else:
                        record.revoked_at = now
                        record.revoked_reason = "expired"
                        error = AuthError(401, "session_expired", "登录已超时，请重新登录")
                else:
                    last_seen = as_utc(record.last_seen_at) or created_at
                    if (now - last_seen).total_seconds() >= LAST_SEEN_WRITE_INTERVAL_SECONDS:
                        record.last_seen_at = now
                    context = SessionContext(
                        session_id=record.id,
                        user=_view(user),
                        ip=record.ip,
                        user_agent=record.user_agent,
                        created_at=created_at,
                        expires_at=expires_at,
                    )
        if error is not None:
            raise error
        assert context is not None
        return context

    def refresh(self, raw_refresh_token: str | None) -> tuple[SessionContext, str, str]:
        if not raw_refresh_token:
            raise AuthError(401, "unauthenticated", "请重新登录")
        token_hash = _token_hash(raw_refresh_token)
        now = datetime.now(timezone.utc)
        error: AuthError | None = None
        result: tuple[SessionContext, str, str] | None = None
        with session_scope(self._registry) as session:
            record = session.scalar(
                select(UserSession).where(
                    (UserSession.refresh_token_hash == token_hash)
                    | (UserSession.previous_refresh_token_hash == token_hash)
                )
            )
            if record is None:
                error = AuthError(401, "unauthenticated", "登录已失效，请重新登录")
            else:
                user = session.get(User, record.user_id)
                refresh_expires_at = as_utc(record.refresh_expires_at)
                previous_valid_until = as_utc(record.previous_refresh_valid_until)
                if record.revoked_at is not None:
                    error = AuthError(
                        401,
                        "session_revoked",
                        "账号已在其他位置登录，当前会话已退出",
                        extra={
                            "reason": record.revoked_reason or "revoked",
                            "replaced_by_ip": record.replaced_by_ip,
                        },
                    )
                elif user is None or user.deleted_at is not None or user.status != STATUS_ACTIVE:
                    record.revoked_at = now
                    record.revoked_reason = "account_disabled"
                    error = AuthError(401, "account_disabled", "账号已被禁用")
                elif refresh_expires_at is None or refresh_expires_at <= now:
                    record.revoked_at = now
                    record.revoked_reason = "expired"
                    error = AuthError(401, "session_expired", "登录已超时，请重新登录")
                elif record.refresh_token_hash != token_hash and (
                    previous_valid_until is None or previous_valid_until <= now
                ):
                    # A rotated refresh token was replayed after the grace
                    # window: treat it as stolen and kill the session.
                    record.revoked_at = now
                    record.revoked_reason = "refresh_reuse"
                    self._audit(
                        session,
                        actor=_view(user) if user is not None else None,
                        action="auth.session.revoked",
                        target_type="user",
                        target_id=user.id if user is not None else None,
                        detail={"reason": "refresh_reuse"},
                        ip=record.ip,
                        user_agent=record.user_agent,
                    )
                    error = AuthError(
                        401, "session_revoked", "登录状态异常，已退出全部会话"
                    )
                else:
                    assert user is not None
                    created_at = as_utc(record.created_at) or now
                    new_refresh = secrets.token_urlsafe(48)
                    new_access = secrets.token_urlsafe(32)
                    record.previous_refresh_token_hash = record.refresh_token_hash
                    record.previous_refresh_valid_until = now + timedelta(
                        seconds=self.settings.refresh_grace_seconds
                    )
                    record.refresh_token_hash = _token_hash(new_refresh)
                    record.token_hash = _token_hash(new_access)
                    record.expires_at = now + timedelta(seconds=self.settings.access_seconds)
                    record.refresh_expires_at = min(
                        now + timedelta(seconds=self.settings.refresh_seconds),
                        created_at + timedelta(seconds=self.settings.absolute_seconds),
                    )
                    record.last_seen_at = now
                    result = (
                        SessionContext(
                            session_id=record.id,
                            user=_view(user),
                            ip=record.ip,
                            user_agent=record.user_agent,
                            created_at=created_at,
                            expires_at=as_utc(record.expires_at) or now,
                        ),
                        new_access,
                        new_refresh,
                    )
        if error is not None:
            raise error
        assert result is not None
        return result

    def logout(
        self,
        raw_token: str | None,
        refresh_token: str | None = None,
        *,
        ip: str | None = None,
    ) -> None:
        now = datetime.now(timezone.utc)
        hashes = [h for h in (
            _token_hash(raw_token) if raw_token else None,
            _token_hash(refresh_token) if refresh_token else None,
        ) if h]
        if not hashes:
            return
        with session_scope(self._registry) as session:
            record = session.scalar(
                select(UserSession).where(
                    (UserSession.token_hash.in_(hashes))
                    | (UserSession.refresh_token_hash.in_(hashes))
                    | (UserSession.previous_refresh_token_hash.in_(hashes))
                )
            )
            if record is None or record.revoked_at is not None:
                return
            record.revoked_at = now
            record.revoked_reason = "logout"
            record.revoked_by_ip = ip
            user = session.get(User, record.user_id)
            if user is not None:
                self._audit(
                    session,
                    actor=_view(user),
                    action="auth.logout",
                    target_type="user",
                    target_id=user.id,
                    detail={"username": user.username},
                    ip=ip,
                    user_agent=record.user_agent,
                )

    # --------------------------------------------------------------- password

    def change_password(
        self,
        context: SessionContext,
        current_password: str,
        new_password: str,
        *,
        ip: str | None = None,
        user_agent: str | None = None,
    ) -> UserView:
        now = datetime.now(timezone.utc)
        error: AuthError | None = None
        result: UserView | None = None
        with session_scope(self._registry) as session:
            user = session.get(User, context.user.id)
            if user is None or user.deleted_at is not None:
                raise AuthError(401, "account_disabled", "账号不可用")
            if not verify_password_or_dummy(user.password_hash, current_password):
                raise AuthError(400, "invalid_current_password", "当前密码不正确")
            try:
                validate_password_policy(new_password, username=user.username)
            except PasswordPolicyError as exc:
                raise AuthError(400, "weak_password", str(exc)) from exc
            user.password_hash = hash_password(new_password)
            user.password_changed_at = now
            user.must_change_password = False
            user.failed_login_count = 0
            user.locked_until = None
            self._revoke_sessions(
                session,
                user.id,
                now,
                reason="password_changed",
                revoked_by_ip=ip,
                keep_session_id=context.session_id,
            )
            self._audit(
                session,
                actor=_view(user),
                action="auth.password.changed",
                target_type="user",
                target_id=user.id,
                detail={"username": user.username},
                ip=ip,
                user_agent=user_agent,
            )
            result = _view(user)
        if error is not None:
            raise error
        assert result is not None
        return result

    # ------------------------------------------------------------ user admin

    def list_users(
        self, *, query: str | None = None, status: str | None = None, page: int = 1, page_size: int = 20
    ) -> tuple[list[UserView], int]:
        page = max(1, page)
        page_size = max(1, min(page_size, 100))
        with session_scope(self._registry) as session:
            statement = select(User).where(User.deleted_at.is_(None))
            if status:
                statement = statement.where(User.status == status)
            if query:
                needle = f"%{query.strip().lower()}%"
                statement = statement.where(
                    func.lower(User.username).like(needle)
                    | func.lower(User.display_name).like(needle)
                )
            total = session.scalar(
                select(func.count()).select_from(statement.subquery())
            ) or 0
            users = session.scalars(
                statement.order_by(User.created_at.asc())
                .offset((page - 1) * page_size)
                .limit(page_size)
            ).all()
            return [_view(user) for user in users], int(total)

    def find_user_by_username(self, username: str) -> UserView | None:
        with session_scope(self._registry) as session:
            user = session.scalar(
                select(User).where(func.lower(User.username) == username.strip().lower())
            )
            if user is None or user.deleted_at is not None:
                return None
            return _view(user)

    def get_user(self, user_id: str) -> UserView:
        with session_scope(self._registry) as session:
            user = session.get(User, user_id)
            if user is None or user.deleted_at is not None:
                raise AuthError(404, "user_not_found", "用户不存在")
            return _view(user)

    def create_user(
        self,
        *,
        username: str,
        display_name: str,
        password: str,
        actor: UserView | None,
        ip: str | None = None,
        user_agent: str | None = None,
        must_change_password: bool = True,
    ) -> UserView:
        try:
            normalized = validate_username(username)
        except PasswordPolicyError as exc:
            raise AuthError(400, "invalid_username", str(exc)) from exc
        try:
            validate_password_policy(password, username=normalized)
        except PasswordPolicyError as exc:
            raise AuthError(400, "weak_password", str(exc)) from exc
        now = datetime.now(timezone.utc)
        user_id = uuid.uuid4().hex
        with session_scope(self._registry) as session:
            existing = session.scalar(
                select(User).where(func.lower(User.username) == normalized.lower())
            )
            if existing is not None:
                raise AuthError(409, "username_exists", "用户名已存在")
            session.add(
                User(
                    id=user_id,
                    username=normalized,
                    password_hash=hash_password(password),
                    display_name=(display_name or normalized).strip()[:120],
                    role=ROLE_MEMBER,
                    status=STATUS_ACTIVE,
                    must_change_password=must_change_password,
                    created_by=actor.id if actor else None,
                    password_changed_at=now,
                    updated_at=now,
                )
            )
            try:
                session.flush()
            except IntegrityError as exc:
                raise AuthError(409, "username_exists", "用户名已存在") from exc
            self._audit(
                session,
                actor=actor,
                action="user.created",
                target_type="user",
                target_id=user_id,
                detail={"username": normalized, "display_name": display_name},
                ip=ip,
                user_agent=user_agent,
            )
            created = session.get(User, user_id)
            assert created is not None
            return _view(created)

    def update_user(
        self,
        user_id: str,
        *,
        display_name: str | None = None,
        status: str | None = None,
        actor: UserView | None,
        ip: str | None = None,
        user_agent: str | None = None,
    ) -> UserView:
        now = datetime.now(timezone.utc)
        with session_scope(self._registry) as session:
            user = session.get(User, user_id)
            if user is None or user.deleted_at is not None:
                raise AuthError(404, "user_not_found", "用户不存在")
            if user.role == ROLE_SUPER_ADMIN and status == STATUS_DISABLED:
                raise AuthError(403, "forbidden", "不能禁用超级管理员")
            if actor is not None and actor.id == user.id and status == STATUS_DISABLED:
                raise AuthError(403, "forbidden", "不能禁用当前登录账号")
            changed: dict[str, object] = {}
            if display_name is not None and display_name.strip() != user.display_name:
                user.display_name = display_name.strip()[:120]
                changed["display_name"] = user.display_name
            if status is not None and status != user.status:
                if status not in {STATUS_ACTIVE, STATUS_DISABLED}:
                    raise AuthError(400, "invalid_status", "状态取值不合法")
                user.status = status
                changed["status"] = status
                if status == STATUS_DISABLED:
                    self._revoke_sessions(
                        session, user.id, now, reason="admin_disable", revoked_by_ip=ip
                    )
            if changed:
                self._audit(
                    session,
                    actor=actor,
                    action=(
                        "user.disabled"
                        if changed.get("status") == STATUS_DISABLED
                        else "user.enabled"
                        if changed.get("status") == STATUS_ACTIVE
                        else "user.updated"
                    ),
                    target_type="user",
                    target_id=user.id,
                    detail={"username": user.username, **changed},
                    ip=ip,
                    user_agent=user_agent,
                )
            return _view(user)

    def reset_password(
        self,
        user_id: str,
        *,
        actor: UserView | None,
        temporary_password: str | None = None,
        ip: str | None = None,
        user_agent: str | None = None,
    ) -> str:
        now = datetime.now(timezone.utc)
        password = temporary_password or generate_temporary_password()
        try:
            validate_password_policy(password, username=None)
        except PasswordPolicyError as exc:
            raise AuthError(400, "weak_password", str(exc)) from exc
        with session_scope(self._registry) as session:
            user = session.get(User, user_id)
            if user is None or user.deleted_at is not None:
                raise AuthError(404, "user_not_found", "用户不存在")
            if actor is not None and actor.id == user.id:
                raise AuthError(403, "forbidden", "请在个人设置中修改自己的密码")
            if user.role == ROLE_SUPER_ADMIN:
                raise AuthError(403, "forbidden", "超级管理员密码只能由本人或运维命令行重置")
            user.password_hash = hash_password(password)
            user.password_changed_at = now
            user.must_change_password = True
            user.failed_login_count = 0
            user.locked_until = None
            self._revoke_sessions(
                session, user.id, now, reason="admin_reset", revoked_by_ip=ip
            )
            self._audit(
                session,
                actor=actor,
                action="user.password_reset",
                target_type="user",
                target_id=user.id,
                detail={"username": user.username},
                ip=ip,
                user_agent=user_agent,
            )
        return password

    def unlock_user(
        self,
        user_id: str,
        *,
        actor: UserView | None,
        ip: str | None = None,
        user_agent: str | None = None,
    ) -> UserView:
        with session_scope(self._registry) as session:
            user = session.get(User, user_id)
            if user is None or user.deleted_at is not None:
                raise AuthError(404, "user_not_found", "用户不存在")
            user.failed_login_count = 0
            user.locked_until = None
            self._audit(
                session,
                actor=actor,
                action="user.unlocked",
                target_type="user",
                target_id=user.id,
                detail={"username": user.username},
                ip=ip,
                user_agent=user_agent,
            )
            return _view(user)

    def delete_user(
        self,
        user_id: str,
        *,
        actor: UserView | None,
        ip: str | None = None,
        user_agent: str | None = None,
    ) -> None:
        now = datetime.now(timezone.utc)
        with session_scope(self._registry) as session:
            user = session.get(User, user_id)
            if user is None or user.deleted_at is not None:
                raise AuthError(404, "user_not_found", "用户不存在")
            if user.role == ROLE_SUPER_ADMIN:
                raise AuthError(403, "forbidden", "不能删除超级管理员")
            if actor is not None and actor.id == user.id:
                raise AuthError(403, "forbidden", "不能删除当前登录账号")
            user.deleted_at = now
            user.status = STATUS_DISABLED
            self._revoke_sessions(
                session, user.id, now, reason="admin_delete", revoked_by_ip=ip
            )
            self._audit(
                session,
                actor=actor,
                action="user.deleted",
                target_type="user",
                target_id=user.id,
                detail={"username": user.username},
                ip=ip,
                user_agent=user_agent,
            )

    def list_audit_events(
        self,
        *,
        action: str | None = None,
        actor: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        page: int = 1,
        page_size: int = 50,
    ) -> tuple[list[AuditEvent], int]:
        page = max(1, page)
        page_size = max(1, min(page_size, 200))
        with session_scope(self._registry) as session:
            statement = select(AuditEvent)
            if action:
                statement = statement.where(AuditEvent.action.like(f"{action}%"))
            if actor:
                statement = statement.where(
                    func.lower(AuditEvent.actor_username) == actor.strip().lower()
                )
            if start is not None:
                statement = statement.where(AuditEvent.created_at >= start)
            if end is not None:
                statement = statement.where(AuditEvent.created_at <= end)
            total = session.scalar(
                select(func.count()).select_from(statement.subquery())
            ) or 0
            events = session.scalars(
                statement.order_by(AuditEvent.created_at.desc())
                .offset((page - 1) * page_size)
                .limit(page_size)
            ).all()
            return list(events), int(total)

    # ------------------------------------------------------------- bootstrap

    def super_admin_exists(self) -> bool:
        with session_scope(self._registry) as session:
            return (
                session.scalar(
                    select(func.count())
                    .select_from(User)
                    .where(User.role == ROLE_SUPER_ADMIN)
                )
                or 0
            ) > 0

    def create_super_admin(
        self,
        *,
        username: str = "admin",
        password: str,
        display_name: str = "超级管理员",
        must_change_password: bool = True,
    ) -> UserView:
        try:
            validate_username(username)
            validate_password_policy(password, username=username)
        except PasswordPolicyError as exc:
            raise AuthError(400, "weak_password", str(exc)) from exc
        now = datetime.now(timezone.utc)
        user_id = uuid.uuid4().hex
        with session_scope(self._registry) as session:
            if session.scalar(
                select(func.count()).select_from(User).where(User.role == ROLE_SUPER_ADMIN)
            ):
                existing = session.scalar(
                    select(User).where(User.role == ROLE_SUPER_ADMIN)
                )
                assert existing is not None
                return _view(existing)
            session.add(
                User(
                    id=user_id,
                    username=username,
                    password_hash=hash_password(password),
                    display_name=display_name,
                    role=ROLE_SUPER_ADMIN,
                    status=STATUS_ACTIVE,
                    must_change_password=must_change_password,
                    created_by=None,
                    password_changed_at=now,
                    updated_at=now,
                )
            )
            try:
                session.flush()
            except IntegrityError as exc:
                raise AuthError(409, "username_exists", "用户名已存在") from exc
            self._audit(
                session,
                actor=None,
                action="user.created",
                target_type="user",
                target_id=user_id,
                detail={"username": username, "role": ROLE_SUPER_ADMIN, "bootstrap": True},
                ip=None,
                user_agent=None,
            )
            created = session.get(User, user_id)
            assert created is not None
            return _view(created)

    def reset_password_via_cli(self, username: str, password: str) -> UserView:
        """Break-glass path used by the CLI; never exposed over HTTP."""
        try:
            validate_password_policy(password, username=username)
        except PasswordPolicyError as exc:
            raise AuthError(400, "weak_password", str(exc)) from exc
        now = datetime.now(timezone.utc)
        with session_scope(self._registry) as session:
            user = session.scalar(
                select(User).where(func.lower(User.username) == username.strip().lower())
            )
            if user is None:
                raise AuthError(404, "user_not_found", "用户不存在")
            user.password_hash = hash_password(password)
            user.password_changed_at = now
            user.must_change_password = False
            user.failed_login_count = 0
            user.locked_until = None
            user.status = STATUS_ACTIVE
            self._revoke_sessions(
                session, user.id, now, reason="cli_reset", revoked_by_ip="cli"
            )
            self._audit(
                session,
                actor=None,
                action="user.password_reset",
                target_type="user",
                target_id=user.id,
                detail={"username": user.username, "via": "cli"},
                ip=None,
                user_agent=None,
            )
            return _view(user)

    def revoke_expired_sessions(self) -> int:
        now = datetime.now(timezone.utc)
        with session_scope(self._registry) as session:
            result = session.execute(
                update(UserSession)
                .where(
                    UserSession.revoked_at.is_(None),
                    func.coalesce(
                        UserSession.refresh_expires_at, UserSession.expires_at
                    )
                    < now,
                )
                .values(revoked_at=now, revoked_reason="expired")
            )
            return int(result.rowcount or 0)

    def purge_history(self) -> dict[str, int]:
        now = datetime.now(timezone.utc)
        with session_scope(self._registry) as session:
            sessions_removed = session.execute(
                delete(UserSession).where(
                    (
                        func.coalesce(
                            UserSession.refresh_expires_at, UserSession.expires_at
                        )
                        < now - timedelta(days=SESSION_RETENTION_DAYS)
                    )
                    | (
                        UserSession.revoked_at
                        < now - timedelta(days=SESSION_RETENTION_DAYS)
                    )
                )
            ).rowcount
            attempts_removed = session.execute(
                delete(LoginAttempt).where(
                    LoginAttempt.created_at
                    < now - timedelta(days=LOGIN_ATTEMPT_RETENTION_DAYS)
                )
            ).rowcount
            audits_removed = session.execute(
                delete(AuditEvent).where(
                    AuditEvent.created_at < now - timedelta(days=AUDIT_RETENTION_DAYS)
                )
            ).rowcount
            return {
                "sessions": int(sessions_removed or 0),
                "login_attempts": int(attempts_removed or 0),
                "audit_events": int(audits_removed or 0),
            }

    # --------------------------------------------------------------- private

    def _enforce_rate_limit(
        self, username: str, ip: str | None, now: datetime
    ) -> None:
        window_start = now - timedelta(minutes=self.settings.login_window_minutes)
        with session_scope(self._registry) as session:
            if ip:
                per_ip = session.scalar(
                    select(func.count())
                    .select_from(LoginAttempt)
                    .where(
                        LoginAttempt.ip == ip,
                        LoginAttempt.success.is_(False),
                        LoginAttempt.created_at >= window_start,
                    )
                ) or 0
                if per_ip >= self.settings.failures_per_ip_window:
                    raise AuthError(
                        429,
                        "too_many_attempts",
                        "登录尝试过于频繁，请稍后再试",
                        retry_after=self.settings.login_window_minutes * 60,
                    )
                per_login = session.scalar(
                    select(func.count())
                    .select_from(LoginAttempt)
                    .where(
                        LoginAttempt.username == username.lower(),
                        LoginAttempt.ip == ip,
                        LoginAttempt.success.is_(False),
                        LoginAttempt.created_at >= window_start,
                    )
                ) or 0
                if per_login >= self.settings.failures_per_login_window:
                    raise AuthError(
                        429,
                        "too_many_attempts",
                        "登录尝试过于频繁，请稍后再试",
                        retry_after=self.settings.login_window_minutes * 60,
                    )

    def _record_attempt(
        self, session, username: str, ip: str | None, *, success: bool
    ) -> None:
        session.add(
            LoginAttempt(
                username=username.strip().lower(),
                ip=ip,
                success=success,
                created_at=datetime.now(timezone.utc),
            )
        )

    def _revoke_sessions(
        self,
        session,
        user_id: str,
        now: datetime,
        *,
        reason: str,
        replaced_by_ip: str | None = None,
        revoked_by_ip: str | None = None,
        keep_session_id: str | None = None,
    ) -> int:
        statement = update(UserSession).where(
            UserSession.user_id == user_id,
            UserSession.revoked_at.is_(None),
        )
        if keep_session_id is not None:
            statement = statement.where(UserSession.id != keep_session_id)
        result = session.execute(
            statement.values(
                revoked_at=now,
                revoked_reason=reason,
                replaced_by_ip=replaced_by_ip,
                revoked_by_ip=revoked_by_ip,
            )
        )
        return int(result.rowcount or 0)

    def _audit(
        self,
        session,
        *,
        actor: UserView | None,
        action: str,
        target_type: str | None,
        target_id: str | None,
        detail: dict,
        ip: str | None,
        user_agent: str | None,
    ) -> None:
        session.add(
            AuditEvent(
                id=uuid.uuid4().hex,
                actor_user_id=actor.id if actor else None,
                actor_username=actor.username if actor else "system",
                action=action,
                target_type=target_type,
                target_id=target_id,
                detail_json=json.dumps(detail, ensure_ascii=False, sort_keys=True),
                ip=ip,
                user_agent=(user_agent or "")[:255] or None,
                created_at=datetime.now(timezone.utc),
            )
        )
