from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from yolo_factory.api.app import create_app
from yolo_factory.auth.models import ROLE_SUPER_ADMIN, User, UserSession
from yolo_factory.registry.database import create_registry, session_scope

PUBLIC_PATHS = {"/api/health", "/api/auth/login", "/api/auth/refresh", "/api/auth/logout"}
ADMIN = {"username": "admin", "password": "admin123"}


@pytest.fixture
def storage(tmp_path: Path) -> Path:
    return tmp_path / "storage"


def make_app(storage: Path, monkeypatch: pytest.MonkeyPatch, **environment: str):
    monkeypatch.setenv("AUTH_FORCE_PASSWORD_CHANGE", environment.pop("force_change", "0"))
    for key, value in environment.items():
        monkeypatch.setenv(key, value)
    return create_app(
        storage_root=storage, training_engine="simulation", auth_enabled=True
    )


def login(client: TestClient, username: str = "admin", password: str = "admin123"):
    return client.post(
        "/api/auth/login", json={"username": username, "password": password}
    )


def registry_for(storage: Path):
    return create_registry(storage / "registry" / "factory.db")


# ------------------------------------------------------------------ anonymous


def test_every_route_except_health_requires_login(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch)
    checked = 0
    # Reuse one portal instead of creating a Windows socket pair for every route.
    with TestClient(app) as client:
        for route in app.routes:
            if not isinstance(route, APIRoute):
                continue
            if route.path in PUBLIC_PATHS:
                continue
            path = re.sub(r"\{[^}]+\}", "missing", route.path)
            for method in sorted(route.methods - {"HEAD", "OPTIONS"}):
                if method in {"POST", "PUT", "PATCH"}:
                    response = client.request(method, path, json={})
                else:
                    response = client.request(method, path)
                assert response.status_code == 401, (method, route.path, response.status_code)
                checked += 1
    assert checked > 50


def test_health_stays_public(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch)
    client = TestClient(app)
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/health/details").status_code == 401
    assert client.get('/api/health/', follow_redirects=False).status_code in (200, 307, 308)


def test_api_docs_are_disabled_by_default(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch)
    client = TestClient(app)
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404


# ---------------------------------------------------------------------- login


def test_login_sets_hardened_cookies(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch)
    client = TestClient(app)
    response = login(client)
    assert response.status_code == 200
    access_headers = response.headers.get_list("set-cookie")
    access = next(item for item in access_headers if item.startswith("tf_session="))
    refresh = next(item for item in access_headers if item.startswith("tf_refresh="))
    assert "HttpOnly" in access and "SameSite=strict" in access
    assert "Path=/;" in access or access.endswith("Path=/")
    assert "HttpOnly" in refresh and "path=/api/auth" in refresh.lower()


def test_wrong_password_and_unknown_user_look_identical(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch)
    client = TestClient(app)
    wrong = login(client, "admin", "wrong-password-1")
    unknown = login(client, "nobody", "wrong-password-1")
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()
    assert wrong.json()["detail"]["code"] == "invalid_credentials"


def test_login_rate_limit_blocks_further_attempts(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch)
    client = TestClient(app)
    for _ in range(5):
        assert login(client, "admin", "wrong-password-1").status_code == 401
    blocked = login(client, "admin", "admin123")
    assert blocked.status_code == 429
    assert "Retry-After" in blocked.headers


def _failed_login(client: TestClient, headers: dict[str, str] | None = None):
    return client.post(
        "/api/auth/login",
        json={"username": "admin", "password": "wrong-password-1"},
        headers=headers or {},
    )


def recorded_attempt_ips(storage: Path) -> list[str | None]:
    from yolo_factory.auth.models import LoginAttempt

    with session_scope(registry_for(storage)) as session:
        return list(session.scalars(select(LoginAttempt.ip)))


def test_forwarded_ip_ignored_from_untrusted_peer(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch, AUTH_TRUSTED_PROXIES="10.0.0.0/8")
    # Every attempt claims a different X-Real-IP, but the socket peer is not a
    # trusted proxy, so the header is ignored and each one counts against the
    # same bucket. The per-(username, ip) limiter trips on the sixth.
    for index in range(5):
        client = TestClient(app, client=("203.0.113.7", 50000))
        response = _failed_login(client, {"x-real-ip": f"198.51.100.{index + 1}"})
        assert response.status_code == 401
    blocked = _failed_login(
        TestClient(app, client=("203.0.113.7", 50000)),
        {"x-real-ip": "198.51.100.99"},
    )
    assert blocked.status_code == 429
    assert set(recorded_attempt_ips(storage)) == {"203.0.113.7"}


def test_forwarded_ip_honoured_from_trusted_proxy(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch, AUTH_TRUSTED_PROXIES="10.0.0.0/8")
    # The same nginx peer forwards eight different clients: none of them may be
    # charged for another client's failures.
    for index in range(8):
        client = TestClient(app, client=("10.0.0.5", 50000))
        response = _failed_login(client, {"x-real-ip": f"198.51.100.{index + 1}"})
        assert response.status_code == 401
    assert set(recorded_attempt_ips(storage)) == {
        f"198.51.100.{index + 1}" for index in range(8)
    }


def test_forwarded_for_skips_forged_leftmost_hop(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch, AUTH_TRUSTED_PROXIES="10.0.0.0/8")
    client = TestClient(app, client=("10.0.0.5", 50000))
    # A client that sends `X-Forwarded-For: 1.2.3.4` and reaches nginx from
    # 203.0.113.9 produces "1.2.3.4, 203.0.113.9". The rightmost untrusted hop
    # is the real client; the left end is client-controlled and must not win.
    response = _failed_login(client, {"x-forwarded-for": "1.2.3.4, 203.0.113.9"})
    assert response.status_code == 401
    assert recorded_attempt_ips(storage) == ["203.0.113.9"]


def test_forwarded_for_stops_at_a_malformed_hop(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch, AUTH_TRUSTED_PROXIES="10.0.0.0/8")
    client = TestClient(app, client=("10.0.0.5", 50000))
    response = _failed_login(client, {"x-forwarded-for": "203.0.113.9, not-an-ip"})
    assert response.status_code == 401
    # The walk breaks at the bad hop and falls back to the socket peer instead
    # of trusting anything to its left.
    assert recorded_attempt_ips(storage) == ["10.0.0.5"]


def test_account_locks_across_ips_and_can_be_unlocked(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch)
    for index in range(10):
        # Different peers, not a spoofed header: the account lock must be what
        # trips, not the per-(username, ip) limiter.
        client = TestClient(app, client=(f"198.51.100.{index + 1}", 50000))
        client.post(
            "/api/auth/login",
            json={"username": "admin", "password": "wrong-password-1"},
        )
    client = TestClient(app, client=("198.51.100.200", 50000))
    locked = login(client)
    assert locked.status_code == 429
    from yolo_factory.auth.service import AuthService

    service = AuthService(registry_for(storage))
    admin = service.find_user_by_username("admin")
    assert admin is not None
    service.unlock_user(admin.id, actor=None)
    client.cookies.clear()
    assert login(client).status_code == 200


# --------------------------------------------------------------- single session


def test_new_login_evicts_previous_session(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch)
    first = TestClient(app)
    second = TestClient(app)
    assert login(first).status_code == 200
    assert first.get("/api/auth/me").status_code == 200
    assert login(second).status_code == 200
    kicked = first.get("/api/auth/me")
    assert kicked.status_code == 401
    assert kicked.json()["detail"]["code"] == "session_revoked"
    assert kicked.json()["detail"]["reason"] == "replaced_by_login"
    assert second.get("/api/auth/me").status_code == 200


def test_logout_invalidates_both_tokens(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch)
    client = TestClient(app)
    login(client)
    refresh_token = client.cookies.get("tf_refresh")
    assert client.post("/api/auth/logout").status_code == 204
    assert client.get("/api/auth/me").status_code == 401
    client.cookies.set("tf_refresh", refresh_token, path="/api/auth")
    assert client.post("/api/auth/refresh").status_code == 401


# ---------------------------------------------------------------- dual token


def test_logout_with_the_previous_refresh_token_revokes_the_session(
    storage: Path, monkeypatch
) -> None:
    app = make_app(storage, monkeypatch)
    client = TestClient(app)
    login(client)
    previous_refresh = client.cookies.get("tf_refresh")
    assert client.post("/api/auth/refresh").status_code == 200
    current_refresh = client.cookies.get("tf_refresh")
    assert current_refresh != previous_refresh

    # A second tab still holding the pre-rotation cookie logs out.
    client.cookies.clear()
    client.cookies.set("tf_refresh", previous_refresh, path="/api/auth")
    assert client.post("/api/auth/logout").status_code == 204

    client.cookies.clear()
    client.cookies.set("tf_refresh", current_refresh, path="/api/auth")
    assert client.post("/api/auth/refresh").status_code == 401


def test_refresh_rotates_both_tokens(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch)
    client = TestClient(app)
    login(client)
    old_access = client.cookies.get("tf_session")
    old_refresh = client.cookies.get("tf_refresh")
    response = client.post("/api/auth/refresh")
    assert response.status_code == 200
    assert client.cookies.get("tf_session") != old_access
    assert client.cookies.get("tf_refresh") != old_refresh
    assert client.get("/api/auth/me").status_code == 200


def test_expired_access_token_can_be_refreshed(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch)
    client = TestClient(app)
    login(client)
    registry = registry_for(storage)
    with session_scope(registry) as session:
        record = session.scalar(select(UserSession))
        assert record is not None
        record.expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
    expired = client.get("/api/auth/me")
    assert expired.status_code == 401
    assert expired.json()["detail"]["code"] == "access_expired"
    assert client.post("/api/auth/refresh").status_code == 200
    assert client.get("/api/auth/me").status_code == 200


def test_expired_refresh_token_ends_the_session(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch)
    client = TestClient(app)
    login(client)
    registry = registry_for(storage)
    with session_scope(registry) as session:
        record = session.scalar(select(UserSession))
        assert record is not None
        record.expires_at = datetime.now(timezone.utc) - timedelta(minutes=2)
        record.refresh_expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
    response = client.get("/api/auth/me")
    assert response.status_code == 401
    assert response.json()["detail"]["code"] == "session_expired"
    assert client.post("/api/auth/refresh").status_code == 401


def test_replayed_rotated_refresh_token_revokes_the_session(
    storage: Path, monkeypatch
) -> None:
    app = make_app(storage, monkeypatch, AUTH_REFRESH_GRACE_SECONDS="0")
    client = TestClient(app)
    login(client)
    old_refresh = client.cookies.get("tf_refresh")
    assert client.post("/api/auth/refresh").status_code == 200
    client.cookies.clear()
    client.cookies.set(
        "tf_refresh", old_refresh, path="/api/auth", domain="testserver.local"
    )
    replay = client.post("/api/auth/refresh")
    assert replay.status_code == 401
    assert replay.json()["detail"]["code"] == "session_revoked"
    assert client.get("/api/auth/me").status_code == 401


# ------------------------------------------------------------------- super admin


def test_only_one_super_admin_can_exist(storage: Path, monkeypatch) -> None:
    make_app(storage, monkeypatch)
    registry = registry_for(storage)
    with pytest.raises(IntegrityError):
        with session_scope(registry) as session:
            session.add(
                User(
                    id="second-admin",
                    username="admin2",
                    password_hash="scrypt$1$1$1$YQ==$YQ==",
                    display_name="second",
                    role=ROLE_SUPER_ADMIN,
                    status="active",
                )
            )


def test_super_admin_cannot_be_deleted_or_disabled(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch)
    client = TestClient(app)
    login(client)
    admin_id = client.get("/api/auth/me").json()["user"]["id"]
    assert client.delete(f"/api/admin/users/{admin_id}").status_code == 403
    assert (
        client.patch(f"/api/admin/users/{admin_id}", json={"status": "disabled"}).status_code
        == 403
    )


# ---------------------------------------------------------------- user admin


def _create_member(client: TestClient, username: str = "alice") -> dict:
    response = client.post(
        "/api/admin/users",
        json={
            "username": username,
            "display_name": username.title(),
            "password": "alice12345",
        },
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_member_cannot_reach_admin_endpoints(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch)
    admin_client = TestClient(app)
    login(admin_client)
    _create_member(admin_client)
    member = TestClient(app)
    assert login(member, "alice", "alice12345").status_code == 200
    assert member.get("/api/admin/users").status_code == 403


def test_uploaded_weight_endpoints_require_operator(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch)
    admin = TestClient(app)
    assert login(admin).status_code == 200
    _create_member(admin)
    member = TestClient(app)
    assert login(member, "alice", "alice12345").status_code == 200
    assert member.post('/api/auth/password', json={'current_password': 'alice12345', 'new_password': 'aliceNew12345'}).status_code == 200
    file = {'file': ('weights.pt', b'weights', 'application/octet-stream')}
    assert member.post('/api/training-weight-mapping/check-upload', data={'dataset_release_id': 'missing'}, files=file).status_code == 403
    fields = {'name': 'test', 'task_type': 'detect', 'dataset_release_id': 'missing'}
    weight = {'base_model_file': ('weights.pt', b'weights', 'application/octet-stream')}
    assert member.post('/api/training-runs/upload', data=fields, files=weight).status_code == 403
    assert admin.post('/api/training-runs/upload', data=fields, files=weight).status_code != 403
    app.state.imported_model_repository.create(model_id='outside', name='external', task_type='detect',
        artifact_format='pt', original_name='external.pt', artifact_path=str(storage / 'external.pt'),
        size_bytes=1, sha256='a' * 64, class_names=('x',))
    source = {'model_source': 'imported_model:outside'}
    assert member.post('/api/frame-batches/missing/prelabel', json=source).status_code == 403
    assert member.post('/api/annotation-images/missing/detect', json=source | {'revision': 0}).status_code == 403
    assert member.post('/api/inference-runs', json={'imported_model_id': 'outside', 'mode': 'image',
        'runtime': 'pt', 'sources': ['missing.jpg']}).status_code == 403


def test_member_cannot_read_audit_after_password_change(storage: Path, monkeypatch) -> None:
    from yolo_factory.auth.models import AuditEvent
    monkeypatch.setenv('YOLO_FACTORY_TASK_CONFIG_DIR', str(storage / 'configs'))
    app = make_app(storage, monkeypatch)
    admin = TestClient(app)
    login(admin)
    _create_member(admin)
    member = TestClient(app)
    assert login(member, 'alice', 'alice12345').status_code == 200
    assert member.post('/api/auth/password', json={'current_password': 'alice12345', 'new_password': 'aliceNew12345'}).status_code == 200
    created = member.post('/api/tasks', json={'id': 'member-task', 'task_type': 'detect', 'classes': ['defect']})
    assert created.status_code == 201, created.text
    with session_scope(app.state.registry) as session:
        event = session.scalar(select(AuditEvent).where(AuditEvent.action == 'task.create', AuditEvent.target_id == 'member-task'))
        assert event.actor_username == 'alice'
    response = member.get('/api/admin/audit-events', params={'actor': 'admin'})
    assert response.status_code == 403
    assert response.json()['detail']['code'] == 'forbidden'


def test_created_member_must_change_password_first(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch)
    admin_client = TestClient(app)
    login(admin_client)
    _create_member(admin_client)
    member = TestClient(app)
    assert login(member, "alice", "alice12345").status_code == 200
    blocked = member.get("/api/dashboard")
    assert blocked.status_code == 403
    assert blocked.json()["detail"]["code"] == "password_change_required"
    changed = member.post(
        "/api/auth/password",
        json={"current_password": "alice12345", "new_password": "aliceNew12345"},
    )
    assert changed.status_code == 200
    assert member.get("/api/dashboard").status_code == 200


def test_duplicate_username_is_rejected_case_insensitively(
    storage: Path, monkeypatch
) -> None:
    app = make_app(storage, monkeypatch)
    client = TestClient(app)
    login(client)
    _create_member(client)
    duplicate = client.post(
        "/api/admin/users",
        json={"username": "ALICE", "display_name": "Alice", "password": "alice12345"},
    )
    assert duplicate.status_code == 409
    assert duplicate.json()["detail"]["code"] == "username_exists"


def test_weak_password_is_rejected(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch)
    client = TestClient(app)
    login(client)
    response = client.post(
        "/api/admin/users",
        json={"username": "bob", "display_name": "Bob", "password": "short"},
    )
    assert response.status_code == 422 or response.status_code == 400


def test_admin_reset_password_revokes_sessions_and_forces_change(
    storage: Path, monkeypatch
) -> None:
    app = make_app(storage, monkeypatch)
    admin_client = TestClient(app)
    login(admin_client)
    member_data = _create_member(admin_client)
    member = TestClient(app)
    login(member, "alice", "alice12345")
    member.post(
        "/api/auth/password",
        json={"current_password": "alice12345", "new_password": "aliceNew12345"},
    )
    assert member.get("/api/dashboard").status_code == 200

    reset = admin_client.post(
        f"/api/admin/users/{member_data['id']}/reset-password"
    )
    assert reset.status_code == 200
    temporary = reset.json()["temporary_password"]
    assert len(temporary) >= 12
    assert member.get("/api/dashboard").status_code == 401
    resumed = TestClient(app)
    assert login(resumed, "alice", temporary).status_code == 200
    assert resumed.get("/api/auth/me").json()["user"]["must_change_password"] is True


def test_deleted_user_disappears_and_username_stays_reserved(
    storage: Path, monkeypatch
) -> None:
    app = make_app(storage, monkeypatch)
    client = TestClient(app)
    login(client)
    member_data = _create_member(client)
    assert client.delete(f"/api/admin/users/{member_data['id']}").status_code == 204
    listing = client.get("/api/admin/users").json()
    assert all(item["username"] != "alice" for item in listing["items"])
    reused = client.post(
        "/api/admin/users",
        json={"username": "alice", "display_name": "Alice", "password": "alice12345"},
    )
    assert reused.status_code == 409
    assert login(TestClient(app), "alice", "alice12345").status_code == 401


def test_disabling_user_kills_its_session(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch)
    admin_client = TestClient(app)
    login(admin_client)
    member_data = _create_member(admin_client)
    member = TestClient(app)
    login(member, "alice", "alice12345")
    member.post(
        "/api/auth/password",
        json={"current_password": "alice12345", "new_password": "aliceNew12345"},
    )
    assert member.get("/api/dashboard").status_code == 200
    assert (
        admin_client.patch(
            f"/api/admin/users/{member_data['id']}", json={"status": "disabled"}
        ).status_code
        == 200
    )
    assert member.get("/api/dashboard").status_code == 401


# --------------------------------------------------------------- password change


def test_password_change_requires_current_password(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch)
    client = TestClient(app)
    login(client)
    response = client.post(
        "/api/auth/password",
        json={"current_password": "not-the-password", "new_password": "brandNew123"},
    )
    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "invalid_current_password"


def test_password_change_enforces_policy(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch)
    client = TestClient(app)
    login(client)
    response = client.post(
        "/api/auth/password",
        json={"current_password": "admin123", "new_password": "password"},
    )
    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "weak_password"


# -------------------------------------------------------------------- security


def test_cross_site_post_is_rejected(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch)
    client = TestClient(app)
    response = client.post(
        "/api/auth/login",
        json={"username": "admin", "password": "admin123"},
        headers={"origin": "https://evil.example", "host": "factory.example.com"},
    )
    assert response.status_code == 403


def test_local_development_origin_is_allowed(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch)
    client = TestClient(app)
    response = client.post(
        "/api/auth/login",
        json={"username": "admin", "password": "admin123"},
        headers={"origin": "http://localhost:5173", "host": "127.0.0.1:8000"},
    )
    assert response.status_code == 200


def test_secure_cookie_when_forwarded_proto_is_https(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch)
    client = TestClient(app)
    response = client.post(
        "/api/auth/login",
        json={"username": "admin", "password": "admin123"},
        headers={"x-forwarded-proto": "https"},
    )
    assert response.status_code == 200
    assert all(
        "secure" in header.lower()
        for header in response.headers.get_list("set-cookie")
    )


def test_audit_log_records_login_and_user_changes(storage: Path, monkeypatch) -> None:
    app = make_app(storage, monkeypatch)
    client = TestClient(app)
    login(client)
    _create_member(client)
    events = client.get("/api/admin/audit-events?page_size=100").json()["items"]
    actions = {event["action"] for event in events}
    assert "auth.login.success" in actions
    assert "user.created" in actions


def test_business_task_audit_ownership_and_filters(storage: Path, monkeypatch) -> None:
    from yolo_factory.registry.models import Task
    monkeypatch.setenv('YOLO_FACTORY_TASK_CONFIG_DIR', str(storage / 'configs'))
    app = make_app(storage, monkeypatch)
    with TestClient(app) as client:
        assert login(client).status_code == 200
        created = client.post('/api/tasks', json={'id': 'audit-task', 'task_type': 'detect', 'classes': ['defect']})
        assert created.status_code == 201, created.text
        changed = client.patch('/api/tasks/audit-task', json={'append_classes': [{'name': 'crack', 'display_name': '裂纹'}]})
        assert changed.status_code == 200, changed.text
        events = client.get('/api/admin/audit-events', params={'actor': 'admin', 'action': 'task.', 'start': '2000-01-01T00:00:00Z', 'end': '2100-01-01T00:00:00Z'}).json()
        assert events['total'] == 2
        assert {item['action'] for item in events['items']} == {'task.create', 'task.classes_append'}
        assert all(item['target_id'] == 'audit-task' for item in events['items'])
        assert all(set(item['detail']) == {'summary'} for item in events['items'])
        assert '裂纹' not in str(events)
        assert len(client.get('/api/admin/audit-events', params={'action': 'task.', 'page_size': 1, 'page': 2}).json()['items']) == 1
        assert client.get('/api/admin/audit-events', params={'action': 'task.', 'end': '2000-01-01T00:00:00Z'}).json()['total'] == 0
        with session_scope(app.state.registry) as session:
            task = session.get(Task, 'audit-task')
            admin = session.scalar(select(User).where(User.username == 'admin'))
            assert task.created_by == task.updated_by == admin.id


def test_business_audit_local_actor_and_audit_failure_do_not_block_writes(storage: Path, monkeypatch) -> None:
    from contextlib import contextmanager
    from yolo_factory.auth.models import AuditEvent
    from yolo_factory.registry.models import Task
    from yolo_factory.api import business_audit

    app = create_app(storage_root=storage, task_config_dir=storage / 'configs', training_engine='simulation', auth_enabled=False)
    configured = {(method, route.path) for route in app.routes if isinstance(route, APIRoute) for method in route.methods}
    assert set(business_audit.ROUTES) <= configured
    with TestClient(app) as client:
        response = client.post('/api/tasks', json={'id': 'local-one', 'task_type': 'detect', 'classes': ['defect']})
        assert response.status_code == 201, response.text
        assert client.post('/api/recycle-bin/purge-expired').status_code == 200
        with session_scope(app.state.registry) as session:
            event = session.scalar(select(AuditEvent).where(AuditEvent.action == 'task.create'))
            assert event.actor_username == 'system'
            assert session.get(Task, 'local-one').created_by == 'system'
            cleanup = session.scalar(select(AuditEvent).where(AuditEvent.action == 'frame.purge_expired'))
            assert cleanup.target_type == 'recycle_bin' and cleanup.target_id == 'expired'
        @contextmanager
        def fail_audit(_registry):
            raise OSError('audit unavailable')
            yield
        monkeypatch.setattr(business_audit, 'session_scope', fail_audit)
        response = client.post('/api/tasks', json={'id': 'local-two', 'task_type': 'detect', 'classes': ['defect']})
        assert response.status_code == 201
        with session_scope(app.state.registry) as session:
            assert session.get(Task, 'local-two') is not None


def test_login_never_stores_raw_password(storage: Path, monkeypatch) -> None:
    make_app(storage, monkeypatch)
    registry = registry_for(storage)
    with session_scope(registry) as session:
        user = session.scalar(select(User).where(User.username == "admin"))
        assert user is not None
        assert "admin123" not in user.password_hash
        assert user.password_hash.startswith("scrypt$")
    database_bytes = (storage / "registry" / "factory.db").read_bytes()
    assert b"admin123" not in database_bytes
