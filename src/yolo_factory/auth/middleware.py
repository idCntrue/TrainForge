from __future__ import annotations

import ipaddress
from urllib.parse import urlsplit

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware
from yolo_factory.auth.dependencies import PUBLIC_PATHS
from yolo_factory.auth.service import AuthError

SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network

TRUSTED_PROXIES_ENV = "AUTH_TRUSTED_PROXIES"

# Defaults cover the two ways this API is deployed: the docker-compose network
# (RFC 1918) and a local run behind a proxy on loopback. Anything else — a
# public client connecting directly — is its own peer address, so a forged
# X-Real-IP cannot move it into another rate-limit bucket. Set
# AUTH_TRUSTED_PROXIES explicitly to narrow this to the real proxy subnet.
DEFAULT_TRUSTED_PROXIES = (
    "127.0.0.0/8",
    "::1/128",
    "10.0.0.0/8",
    "172.16.0.0/12",
    "192.168.0.0/16",
)
_DEFAULT_TRUSTED_NETWORKS: tuple[IPNetwork, ...] = tuple(
    ipaddress.ip_network(item) for item in DEFAULT_TRUSTED_PROXIES
)

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "same-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Cross-Origin-Opener-Policy": "same-origin",
}


def auth_error_response(exc: AuthError) -> JSONResponse:
    headers = {'Retry-After': str(exc.retry_after)} if exc.retry_after else {}
    return JSONResponse(status_code=exc.status_code,
                        content={'detail': {'code': exc.code, 'message': exc.message, **exc.extra}},
                        headers=headers)


class EarlyAuthMiddleware:
    """Authenticate API request headers before the application reads a body.

    The resolved immutable context belongs only to this ASGI request scope. A
    later token rotation cannot invalidate an already accepted upload.
    """
    def __init__(self, app, *, service):
        self.app = app
        self.service = service

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            await self.app(scope, receive, send)
            return
        path = scope.get('path', '')
        if not path.startswith('/api/') or (path.rstrip('/') or '/') in PUBLIC_PATHS or scope.get('method') == 'OPTIONS':
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        service = self.service
        try:
            context = await run_in_threadpool(service.resolve, request.cookies.get(service.settings.cookie_name))
        except AuthError as exc:
            await auth_error_response(exc)(scope, receive, send)
            return
        request.state.auth_session = context
        request.state.auth_user = context.user
        await self.app(scope, receive, send)


def parse_address(value: str | None) -> IPAddress | None:
    """Parse an address, tolerating the brackets/port nginx may leave on IPv6."""
    candidate = (value or "").strip()
    if not candidate:
        return None
    if candidate.startswith("["):
        closing = candidate.find("]")
        if closing < 0:
            return None
        candidate = candidate[1:closing]
    elif candidate.count(":") == 1:
        candidate = candidate.split(":", 1)[0]
    try:
        return ipaddress.ip_address(candidate)
    except ValueError:
        return None


def trusted_proxy_networks_from_environment(environment) -> tuple[IPNetwork, ...]:
    raw = (environment.get(TRUSTED_PROXIES_ENV) or "").strip()
    entries = [item.strip() for item in raw.split(",") if item.strip()] or list(
        DEFAULT_TRUSTED_PROXIES
    )
    networks: list[IPNetwork] = []
    for entry in entries:
        try:
            networks.append(ipaddress.ip_network(entry, strict=False))
        except ValueError as exc:
            raise ValueError(
                f"{TRUSTED_PROXIES_ENV} contains an invalid network: {entry!r}"
            ) from exc
    return tuple(networks)


def _trusted_networks(request: Request) -> tuple[IPNetwork, ...]:
    return getattr(
        request.app.state, "trusted_proxy_networks", _DEFAULT_TRUSTED_NETWORKS
    )


def _is_trusted_proxy(address: IPAddress, networks: tuple[IPNetwork, ...]) -> bool:
    return any(
        address.version == network.version and address in network
        for network in networks
    )


def client_ip(request: Request) -> str | None:
    """Return the real client address, trusting forwarding headers only from a proxy.

    Forwarding headers are attacker-controlled unless a proxy we trust rewrote
    them. So they are read only when the socket peer itself is in the trusted
    proxy networks; everyone else is identified by its own peer address.
    """
    peer_text = request.client.host if request.client is not None else None
    peer = parse_address(peer_text)
    if peer is None:
        return peer_text or None
    networks = _trusted_networks(request)
    if not _is_trusted_proxy(peer, networks):
        return str(peer)
    real = parse_address(request.headers.get("x-real-ip"))
    if real is not None:
        return str(real)
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        hops = [hop.strip() for hop in forwarded.split(",") if hop.strip()]
        # Each proxy appends the address it received from, so walk from the
        # right: skip our own trusted proxies and the first untrusted hop is
        # the real client. The left end is whatever the client sent and can be
        # forged. A malformed hop ends the walk; the peer is the safe fallback.
        for hop in reversed(hops):
            hop_address = parse_address(hop)
            if hop_address is None:
                break
            if not _is_trusted_proxy(hop_address, networks):
                return str(hop_address)
    return str(peer)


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
