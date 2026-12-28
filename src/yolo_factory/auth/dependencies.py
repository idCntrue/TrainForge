from __future__ import annotations

from fastapi import Depends, Request

from yolo_factory.auth.service import AuthError, AuthService, SessionContext

PUBLIC_PATHS = frozenset(
    {
        "/api/health",
        "/api/auth/login",
        # Authenticated by its own refresh cookie, so it must bypass the
        # access-token dependency.
        "/api/auth/refresh",
        # Always allow the client to walk away: it revokes the presented
        # tokens and is idempotent.
        "/api/auth/logout",
    }
)


PASSWORD_CHANGE_ALLOWED = frozenset(
    {
        "/api/auth/me",
        "/api/auth/password",
        "/api/auth/logout",
        "/api/auth/refresh",
    }
)


def require_session(request: Request) -> SessionContext | None:
    if request.url.path in PUBLIC_PATHS:
        return None
    context: SessionContext | None = getattr(request.state, 'auth_session', None)
    if context is None:
        service: AuthService = request.app.state.auth
        raw_token = request.cookies.get(service.settings.cookie_name)
        context = service.resolve(raw_token)
    if context.user.must_change_password and request.url.path not in PASSWORD_CHANGE_ALLOWED:
        raise AuthError(403, "password_change_required", "请先修改初始密码")
    request.state.auth_session = context
    request.state.auth_user = context.user
    return context


def require_super_admin(
    context: SessionContext | None = Depends(require_session),
) -> SessionContext:
    if context is None or not context.user.is_super_admin:
        raise AuthError(403, "forbidden", "仅超级管理员可执行该操作")
    return context


def require_operator(request: Request) -> SessionContext | None:
    """Super-admin guard that stands down when authentication is switched off.

    Destructive and operational endpoints (backups, cascade deletes, model
    publish, model import) must not be reachable by ordinary annotators.  The
    dependency is declared directly instead of via ``Depends(require_session)``
    because local and test deployments run with auth disabled, where
    ``require_session`` would otherwise reject every request.
    """
    if not getattr(request.app.state, "auth_enabled", True):
        return None
    context = require_session(request)
    if context is None:
        raise AuthError(401, 'unauthenticated', '请先登录')
    if not context.user.is_super_admin:
        raise AuthError(403, "forbidden", "仅超级管理员可执行该操作")
    request.state.auth_session = context
    request.state.auth_user = context.user
    return context
