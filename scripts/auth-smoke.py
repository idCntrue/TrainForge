"""Live HTTP smoke test for the TrainForge auth stack (temp storage, real server)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.cookiejar import CookieJar
from pathlib import Path

os.environ["YOLO_FACTORY_ENV"] = "production"
os.environ.pop("YOLO_FACTORY_AUTH_DISABLED", None)
os.environ.pop("AUTH_FORCE_PASSWORD_CHANGE", None)
os.environ.pop("YOLO_FACTORY_ADMIN_USERNAME", None)
os.environ.pop("YOLO_FACTORY_ADMIN_PASSWORD", None)

from uvicorn import Config, Server

from yolo_factory.api.app import create_app

BASE = "http://127.0.0.1:8765"
results: list[tuple[bool, str]] = []


def check(ok: bool, label: str, detail: str = "") -> None:
    results.append((ok, f"{label}{(' — ' + detail) if detail else ''}"))


class Client:
    def __init__(self) -> None:
        self.jar = CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.jar))

    def call(self, method: str, path: str, body=None, origin: str | None = None):
        data = None
        headers = {}
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        if origin:
            headers["Origin"] = origin
        request = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
        try:
            with self.opener.open(request) as response:
                raw = response.read()
                return response.status, dict(response.headers), raw
        except urllib.error.HTTPError as error:
            raw = error.read()
            return error.code, dict(error.headers), raw

    def cookies(self) -> dict[str, str]:
        return {cookie.name: cookie.value for cookie in self.jar}


def main() -> int:
    storage = Path(tempfile.mkdtemp(prefix="tf-auth-smoke-"))
    print(f"storage={storage}")
    app = create_app(storage_root=storage, auth_enabled=True)
    config = Config(app=app, host="127.0.0.1", port=8765, log_level="warning", lifespan="on")
    server = Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.time() + 30
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    if not server.started:
        print("server failed to start")
        return 1

    try:
        anonymous = Client()
        status, _, _ = anonymous.call("GET", "/api/tasks")
        check(status == 401, "匿名访问业务接口被拒", f"status={status}")

        admin = Client()
        status, headers, raw = admin.call(
            "POST", "/api/auth/login", {"username": "admin", "password": "admin123"}
        )
        check(status == 200, "admin/admin123 登录", raw[:120].decode(errors="replace"))
        set_cookie = headers.get("set-cookie", "")
        check("httponly" in set_cookie.lower(), "Cookie 带 HttpOnly")
        check(
            "samesite=strict" in set_cookie.lower().replace(" ", ""),
            "Cookie 带 SameSite=Strict",
        )
        check("tf_refresh" in admin.cookies(), "双 token：refresh 单独下发")

        status, _, _ = admin.call("GET", "/api/tasks")
        check(status == 200, "登录后访问业务接口", f"status={status}")

        second = Client()
        status, _, _ = second.call(
            "POST", "/api/auth/login", {"username": "admin", "password": "admin123"}
        )
        check(status == 200, "同账号第二次登录", f"status={status}")

        status, _, raw = admin.call("GET", "/api/tasks")
        check(status == 401 and b"session_revoked" in raw, "旧会话被新登录挤下线", f"status={status} {raw[:80]!r}")

        status, _, _ = second.call("GET", "/api/tasks")
        check(status == 200, "新会话仍然有效", f"status={status}")

        csrf = Client()
        status, _, _ = csrf.call(
            "POST",
            "/api/auth/login",
            {"username": "admin", "password": "admin123"},
            origin="http://evil.example",
        )
        check(status == 403, "跨站 Origin 被 CSRF 中间件拦截", f"status={status}")

        status, _, _ = second.call("POST", "/api/auth/refresh")
        check(status == 200, "refresh 轮换", f"status={status}")

        status, _, _ = second.call("POST", "/api/auth/logout")
        check(status in (200, 204), "登出", f"status={status}")
        status, _, _ = second.call("GET", "/api/tasks")
        check(status == 401, "登出后会话失效", f"status={status}")

        status, _, _ = anonymous.call("GET", "/api/health")
        check(status == 200, "health 公开", f"status={status}")

        status, _, raw = anonymous.call("GET", "/api/tasks")
        check(b"admin123" not in raw, "响应不含明文密码")
    finally:
        server.should_exit = True
        thread.join(timeout=10)

    passed = sum(1 for ok, _ in results if ok)
    for ok, label in results:
        print(("PASS " if ok else "FAIL ") + label)
    print(f"\n{passed}/{len(results)} passed — storage={storage}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
