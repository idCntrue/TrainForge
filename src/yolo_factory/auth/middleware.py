from __future__ import annotations

from urllib.parse import urlsplit

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "same-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Cross-Origin-Opener-Policy": "same-origin",
}


def client_ip(request: Request) -> str | None:
    real_ip = request.headers.get("x-real-ip")
    if real_ip and real_ip.strip():
        return real_ip.strip()
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        first = forwarded.split(",")[0].strip()
        if first:
            return first
    if request.client is not None:
        return request.client.host
    return None


def _host_without_port(value: str | None) -> str:
    if not value:
        return ""
    candidate = value.strip()
    if candidate.startswith("["):
        closing = candidate.find("]")
        return (candidate[1:closing] if closing > 0 else candidate).lower()
    if candidate.count(":") == 1:
        return candidate.split(":", 1)[0].lower()
    return candidate.lower()


def _is_loopback(value: str | None) -> bool:
    return _host_without_port(value) in LOOPBACK_HOSTS


class AuthSecurityMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, *, trusted_origins: tuple[str, ...] = ()) -> None:
        super().__init__(app)
        self._trusted_origins = {origin.rstrip("/") for origin in trusted_origins if origin}

    async def dispatch(self, request: Request, call_next):
        if request.method not in SAFE_METHODS and not self._origin_allowed(request):
            return JSONResponse(
                status_code=403,
                content={
                    "detail": {
                        "code": "forbidden",
                        "message": "跨站请求被拒绝，请从系统页面重新操作",
                    }
                },
            )
        response = await call_next(request)
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        if request.url.path.startswith("/api/auth/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    def _origin_allowed(self, request: Request) -> bool:
        origin = request.headers.get("origin")
        referer = request.headers.get("referer")
        candidate = origin or referer
        if not candidate:
            # Non-browser clients (curl, scripts, tests) do not send Origin.
            # Browser cross-site POSTs always do, and SameSite=Strict still
            # keeps the session cookie off those requests.
            return True
        normalized = candidate.rstrip("/")
        if normalized in self._trusted_origins:
            return True
        parsed = urlsplit(normalized)
        host_header = request.headers.get("host")
        if parsed.netloc and host_header and parsed.netloc.lower() == host_header.lower():
            return True
        if _is_loopback(parsed.hostname) and _is_loopback(host_header):
            # Vite dev server rewrites Host to the proxy target; both sides are
            # local, so allow it.
            return True
        return False


def trusted_origins_from_environment(environment) -> tuple[str, ...]:
    values: list[str] = []
    for key in ("CORS_ALLOWED_ORIGINS", "AUTH_TRUSTED_ORIGINS"):
        raw = environment.get(key) or ""
        values.extend(item.strip() for item in raw.split(",") if item.strip())
    return tuple(dict.fromkeys(values))
