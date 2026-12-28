import asyncio
from datetime import datetime, timedelta, timezone

from fastapi import Depends, File, Request, UploadFile
from fastapi.testclient import TestClient
from sqlalchemy import select

from yolo_factory.api.app import create_app
from yolo_factory.auth.dependencies import PUBLIC_PATHS, require_operator
from yolo_factory.auth.middleware import EarlyAuthMiddleware
from yolo_factory.auth.models import UserSession
from yolo_factory.registry.database import session_scope


def make_app(tmp_path, monkeypatch, enabled=True, force_change='0'):
    monkeypatch.setenv('AUTH_FORCE_PASSWORD_CHANGE', force_change)
    return create_app(storage_root=tmp_path / 'storage', training_engine='simulation', auth_enabled=enabled)


def login(client):
    result = client.post('/api/auth/login', json={'username': 'admin', 'password': 'admin123'})
    assert result.status_code == 200, result.text


def invoke_early(app, path, cookie=''):
    messages = []
    async def endpoint(scope, receive, send):
        messages.append({'type': 'endpoint'})
    async def receive():
        raise AssertionError('authentication must not read the upload body')
    async def send(message):
        messages.append(message)
    scope = {'type': 'http', 'method': 'POST', 'path': path, 'headers': [(b'cookie', cookie.encode())], 'app': app, 'state': {}}
    asyncio.run(EarlyAuthMiddleware(endpoint, service=app.state.auth)(scope, receive, send))
    return messages, scope


def test_unauthenticated_and_expired_rejected_before_body_read(tmp_path, monkeypatch):
    app = make_app(tmp_path, monkeypatch)
    messages, _ = invoke_early(app, '/api/image-imports')
    assert messages[0]['status'] == 401 and b'unauthenticated' in messages[1]['body']
    with TestClient(app) as client:
        login(client)
        token = client.cookies.get('tf_session')
        with session_scope(app.state.registry) as session:
            record = session.scalar(select(UserSession))
            record.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        messages, _ = invoke_early(app, '/api/image-imports', f'tf_session={token}')
        assert messages[0]['status'] == 401 and b'access_expired' in messages[1]['body']


def test_public_paths_and_disabled_auth_skip_early_resolution(tmp_path, monkeypatch):
    app = make_app(tmp_path, monkeypatch)
    for path in PUBLIC_PATHS:
        messages, _ = invoke_early(app, path)
        assert messages == [{'type': 'endpoint'}]
    disabled = make_app(tmp_path / 'disabled', monkeypatch, enabled=False)
    assert not any(middleware.cls is EarlyAuthMiddleware for middleware in disabled.user_middleware)
    assert TestClient(disabled).get('/api/tasks').status_code == 200


def test_rotated_token_during_upload_reuses_authenticated_context(tmp_path, monkeypatch):
    app = make_app(tmp_path, monkeypatch)
    @app.post('/api/test-slow-upload', dependencies=[Depends(require_operator)])
    async def upload(request: Request, file: UploadFile = File(...)):
        return {'data': (await file.read()).decode(), 'actor': request.state.auth_user.username}
    with TestClient(app) as client:
        login(client)
        token = client.cookies.get('tf_session')
        refresh = client.cookies.get('tf_refresh')
        original = app.state.auth.resolve
        calls = []
        def resolve_then_rotate(value):
            calls.append(value)
            context = original(value)
            app.state.auth.refresh(refresh)
            return context
        monkeypatch.setattr(app.state.auth, 'resolve', resolve_then_rotate)
        response = client.post('/api/test-slow-upload', files={'file': ('example.txt', b'upload-body')})
        assert response.status_code == 200, response.text
        assert response.json() == {'data': 'upload-body', 'actor': 'admin'}
        assert calls == [token]


def test_password_change_policy_and_cors_still_apply(tmp_path, monkeypatch):
    monkeypatch.setenv('CORS_ALLOWED_ORIGINS', 'https://frontend.example')
    app = make_app(tmp_path, monkeypatch, force_change='1')
    with TestClient(app) as client:
        blocked = client.get('/api/tasks', headers={'Origin': 'https://frontend.example'})
        assert blocked.status_code == 401
        assert blocked.headers.get('access-control-allow-origin') == 'https://frontend.example'
        login(client)
        blocked = client.get('/api/tasks')
        assert blocked.status_code == 403 and blocked.json()['detail']['code'] == 'password_change_required'
        assert client.get('/api/auth/me').status_code == 200
        assert client.options('/api/tasks', headers={'Origin': 'https://frontend.example', 'Access-Control-Request-Method': 'POST'}).status_code == 200
