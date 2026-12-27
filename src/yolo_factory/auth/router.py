from __future__ import annotations

import json
from datetime import datetime

from fastapi import APIRouter, Depends, FastAPI, Query, Request, Response
from fastapi.responses import JSONResponse

from yolo_factory.auth.dependencies import require_super_admin
from yolo_factory.auth.middleware import client_ip
from yolo_factory.auth.schemas import (
    AuditEventPageResponse,
    AuditEventResponse,
    CurrentUserResponse,
    LoginRequest,
    LoginResponse,
    PasswordChangeRequest,
    PasswordResetResponse,
    SessionResponse,
    UserCreateRequest,
    UserPageResponse,
    UserResponse,
    UserUpdateRequest,
)
from yolo_factory.auth.service import AuthError, AuthService, SessionContext, UserView


def _user_response(user: UserView) -> UserResponse:
    return UserResponse(
        id=user.id,
        username=user.username,
        display_name=user.display_name,
        role=user.role,
        status=user.status,
        must_change_password=user.must_change_password,
        last_login_at=user.last_login_at,
        last_login_ip=user.last_login_ip,
        locked_until=user.locked_until,
        created_at=user.created_at,
    )


def _cookie_secure(request: Request, settings) -> bool:
    if settings.cookie_secure:
        return True
    forwarded = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
    return request.url.scheme == "https" or forwarded == "https"


def _set_session_cookies(
    response: Response,
    request: Request,
    settings,
    access_token: str,
    refresh_token: str,
) -> None:
    secure = _cookie_secure(request, settings)
    response.set_cookie(
        settings.cookie_name,
        access_token,
        max_age=settings.access_seconds,
        httponly=True,
        samesite="strict",
        secure=secure,
        path="/",
    )
    # The refresh token is only ever sent to the auth endpoints.
    response.set_cookie(
        settings.refresh_cookie_name,
        refresh_token,
        max_age=settings.refresh_seconds,
        httponly=True,
        samesite="strict",
        secure=secure,
        path="/api/auth",
    )


def _clear_session_cookies(response: Response, request: Request, settings) -> None:
    secure = _cookie_secure(request, settings)
    response.delete_cookie(
        settings.cookie_name, path="/", httponly=True, samesite="strict", secure=secure
    )
    response.delete_cookie(
        settings.refresh_cookie_name,
        path="/api/auth",
        httponly=True,
        samesite="strict",
        secure=secure,
    )


def _session_response(context: SessionContext) -> SessionResponse:
    return SessionResponse(
        ip=context.ip,
        user_agent=context.user_agent,
        created_at=context.created_at,
        expires_at=context.expires_at,
    )


def register_auth_routes(app: FastAPI) -> None:
    service: AuthService = app.state.auth
    settings = service.settings

    @app.exception_handler(AuthError)
    async def _auth_error_handler(request: Request, exc: AuthError):
        headers: dict[str, str] = {}
        if exc.retry_after:
            headers["Retry-After"] = str(exc.retry_after)
        detail = {"code": exc.code, "message": exc.message, **exc.extra}
        return JSONResponse(status_code=exc.status_code, content={"detail": detail}, headers=headers)

    auth_router = APIRouter(prefix="/api/auth")

    @auth_router.post("/login", response_model=LoginResponse)
    def login(payload: LoginRequest, request: Request, response: Response) -> LoginResponse:
        user, access_token, refresh_token = service.login(
            payload.username,
            payload.password,
            ip=client_ip(request),
            user_agent=request.headers.get("user-agent"),
        )
        _set_session_cookies(response, request, settings, access_token, refresh_token)
        context = service.resolve(access_token)
        return LoginResponse(user=_user_response(user), session=_session_response(context))

    @auth_router.post("/refresh", response_model=CurrentUserResponse)
    def refresh_session(request: Request, response: Response) -> CurrentUserResponse:
        context, access_token, refresh_token = service.refresh(
            request.cookies.get(settings.refresh_cookie_name)
        )
        _set_session_cookies(response, request, settings, access_token, refresh_token)
        return CurrentUserResponse(
            user=_user_response(context.user),
            session=_session_response(context),
        )

    @auth_router.post("/logout", status_code=204)
    def logout(request: Request, response: Response) -> Response:
        service.logout(
            request.cookies.get(settings.cookie_name),
            request.cookies.get(settings.refresh_cookie_name),
            ip=client_ip(request),
        )
        _clear_session_cookies(response, request, settings)
        response.status_code = 204
        return response

    @auth_router.get("/me", response_model=CurrentUserResponse)
    def current_user(request: Request) -> CurrentUserResponse:
        context: SessionContext | None = getattr(request.state, "auth_session", None)
        if context is None:
            raise AuthError(401, "unauthenticated", "请先登录")
        return CurrentUserResponse(
            user=_user_response(context.user),
            session=_session_response(context),
        )

    @auth_router.post("/password", response_model=UserResponse)
    def change_password(
        payload: PasswordChangeRequest, request: Request
    ) -> UserResponse:
        context: SessionContext | None = getattr(request.state, "auth_session", None)
        if context is None:
            raise AuthError(401, "unauthenticated", "请先登录")
        user = service.change_password(
            context,
            payload.current_password,
            payload.new_password,
            ip=client_ip(request),
            user_agent=request.headers.get("user-agent"),
        )
        return _user_response(user)

    app.include_router(auth_router)

    admin_router = APIRouter(
        prefix="/api/admin",
        dependencies=[Depends(require_super_admin)],
    )

    @admin_router.get("/users", response_model=UserPageResponse)
    def list_users(
        request: Request,
        q: str | None = Query(default=None, max_length=120),
        status: str | None = Query(default=None, pattern="^(active|disabled)$"),
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=20, ge=1, le=100),
    ) -> UserPageResponse:
        users, total = service.list_users(
            query=q, status=status, page=page, page_size=page_size
        )
        return UserPageResponse(
            items=[_user_response(user) for user in users],
            total=total,
            page=page,
            page_size=page_size,
        )

    @admin_router.post("/users", response_model=UserResponse, status_code=201)
    def create_user(payload: UserCreateRequest, request: Request) -> UserResponse:
        actor = request.state.auth_user
        user = service.create_user(
            username=payload.username,
            display_name=payload.display_name,
            password=payload.password,
            actor=actor,
            ip=client_ip(request),
            user_agent=request.headers.get("user-agent"),
        )
        return _user_response(user)

    @admin_router.patch("/users/{user_id}", response_model=UserResponse)
    def update_user(
        user_id: str, payload: UserUpdateRequest, request: Request
    ) -> UserResponse:
        actor = request.state.auth_user
        user = service.update_user(
            user_id,
            display_name=payload.display_name,
            status=payload.status,
            actor=actor,
            ip=client_ip(request),
            user_agent=request.headers.get("user-agent"),
        )
        return _user_response(user)

    @admin_router.post(
        "/users/{user_id}/reset-password", response_model=PasswordResetResponse
    )
    def reset_password(
        user_id: str, request: Request
    ) -> PasswordResetResponse:
        actor = request.state.auth_user
        temporary = service.reset_password(
            user_id,
            actor=actor,
            ip=client_ip(request),
            user_agent=request.headers.get("user-agent"),
        )
        return PasswordResetResponse(temporary_password=temporary)

    @admin_router.post("/users/{user_id}/unlock", response_model=UserResponse)
    def unlock_user(user_id: str, request: Request) -> UserResponse:
        actor = request.state.auth_user
        user = service.unlock_user(
            user_id,
            actor=actor,
            ip=client_ip(request),
            user_agent=request.headers.get("user-agent"),
        )
        return _user_response(user)

    @admin_router.delete("/users/{user_id}", status_code=204)
    def delete_user(user_id: str, request: Request) -> Response:
        actor = request.state.auth_user
        service.delete_user(
            user_id,
            actor=actor,
            ip=client_ip(request),
            user_agent=request.headers.get("user-agent"),
        )
        return Response(status_code=204)

    @admin_router.get("/audit-events", response_model=AuditEventPageResponse)
    def list_audit_events(
        action: str | None = Query(default=None, max_length=64),
        actor: str | None = Query(default=None, max_length=64),
        start: datetime | None = None,
        end: datetime | None = None,
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=50, ge=1, le=200),
    ) -> AuditEventPageResponse:
        events, total = service.list_audit_events(
            action=action, actor=actor, start=start, end=end, page=page, page_size=page_size
        )
        items = []
        for event in events:
            try:
                detail = json.loads(event.detail_json or "{}")
            except ValueError:
                detail = {}
            items.append(
                AuditEventResponse(
                    id=event.id,
                    actor_username=event.actor_username,
                    action=event.action,
                    target_type=event.target_type,
                    target_id=event.target_id,
                    detail=detail,
                    ip=event.ip,
                    created_at=event.created_at,
                )
            )
        return AuditEventPageResponse(
            items=items, total=total, page=page, page_size=page_size
        )

    app.include_router(admin_router)
