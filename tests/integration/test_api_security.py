"""Regression tests for the artifact download and admin-only endpoints.

The external review reproduced a member account downloading ``registry/factory.db``
and ``registry/ai_secret.key`` through ``/api/artifacts``.  These tests pin the
fix: storage reads stay inside the storage root and refuse the registry, and
destructive/operational routes require the super admin.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from yolo_factory.api.app import create_app
from yolo_factory.auth.service import AuthService
from yolo_factory.registry.database import create_registry

ADMIN = {"username": "admin", "password": "admin123"}
MEMBER = {"username": "annotator", "password": "annotator-pass-2026"}


@pytest.fixture
def storage(tmp_path: Path) -> Path:
    return tmp_path / "storage"


def make_app(storage: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AUTH_FORCE_PASSWORD_CHANGE", "0")
    return create_app(storage_root=storage, training_engine="simulation", auth_enabled=True)


def login(client: TestClient, credentials: dict[str, str]):
    return client.post("/api/auth/login", json=credentials)


def admin_client(storage: Path, monkeypatch) -> TestClient:
    client = TestClient(make_app(storage, monkeypatch))
    assert login(client, ADMIN).status_code == 200
    return client


def member_client(storage: Path, monkeypatch) -> TestClient:
    app = make_app(storage, monkeypatch)
    service = AuthService(create_registry(storage / "registry" / "factory.db"))
    service.create_user(
        username=MEMBER["username"],
        display_name="Annotator",
        password=MEMBER["password"],
        actor=None,
        must_change_password=False,
    )
    client = TestClient(app)
    assert login(client, MEMBER).status_code == 200
    return client


# ------------------------------------------------------------ artifact reads


def test_member_cannot_download_the_registry_database(storage: Path, monkeypatch) -> None:
    client = member_client(storage, monkeypatch)
    database = storage / "registry" / "factory.db"
    assert database.is_file()
    response = client.get("/api/artifacts", params={"path": "registry/factory.db"})
    assert response.status_code == 403, response.text
    assert b"SQLite" not in response.content


def test_member_cannot_download_the_ai_secret_key(storage: Path, monkeypatch) -> None:
    client = member_client(storage, monkeypatch)
    key = storage / "registry" / "ai_secret.key"
    assert key.is_file()
    response = client.get("/api/artifacts", params={"path": "registry/ai_secret.key"})
    assert response.status_code == 403, response.text


def test_super_admin_cannot_use_the_artifact_endpoint_for_the_registry(
    storage: Path, monkeypatch
) -> None:
    client = admin_client(storage, monkeypatch)
    response = client.get("/api/artifacts", params={"path": "registry/factory.db"})
    assert response.status_code == 403, response.text


def test_frame_content_cannot_reach_the_registry(storage: Path, monkeypatch) -> None:
    client = member_client(storage, monkeypatch)
    response = client.get(
        "/api/frame-assets/content", params={"path": "registry/factory.db"}
    )
    assert response.status_code == 403, response.text


def test_artifact_path_traversal_stays_rejected(storage: Path, monkeypatch) -> None:
    client = member_client(storage, monkeypatch)
    outside = storage.parent / "outside.txt"
    outside.write_text("not yours", encoding="utf-8")
    response = client.get("/api/artifacts", params={"path": "../outside.txt"})
    assert response.status_code == 403, response.text


def test_artifact_endpoint_hides_dotfiles(storage: Path, monkeypatch) -> None:
    client = member_client(storage, monkeypatch)
    hidden = storage / ".env"
    hidden.write_text("SECRET=1", encoding="utf-8")
    response = client.get("/api/artifacts", params={"path": ".env"})
    assert response.status_code == 403, response.text


def test_artifact_rejects_unknown_storage_directory(storage: Path, monkeypatch) -> None:
    client = member_client(storage, monkeypatch)
    secret = storage / 'internal' / 'settings.json'
    secret.parent.mkdir(parents=True, exist_ok=True)
    secret.write_text('{}', encoding='utf-8')
    assert client.get('/api/artifacts', params={'path': 'internal/settings.json'}).status_code == 403


def test_artifact_rejects_symlink_outside_storage(storage: Path, monkeypatch) -> None:
    client = member_client(storage, monkeypatch)
    outside = storage.parent / 'outside-secret.txt'
    outside.write_text('secret', encoding='utf-8')
    link = storage / 'training-runs' / 'link.txt'
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip('symbolic links unavailable')
    assert client.get('/api/artifacts', params={'path': 'training-runs/link.txt'}).status_code == 403


def test_normal_training_artifacts_stay_readable(storage: Path, monkeypatch) -> None:
    client = member_client(storage, monkeypatch)
    artifact = storage / "training-runs" / "run-1" / "results.csv"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text("epoch,map50\n1,0.5\n", encoding="utf-8")
    response = client.get(
        "/api/artifacts", params={"path": "training-runs/run-1/results.csv"}
    )
    assert response.status_code == 200, response.text
    assert "map50" in response.text


# -------------------------------------------------------- admin-only routes


def test_member_cannot_create_a_database_backup(storage: Path, monkeypatch) -> None:
    client = member_client(storage, monkeypatch)
    response = client.post("/api/operations/database-backups")
    assert response.status_code == 403, response.text


def test_super_admin_can_create_a_database_backup(storage: Path, monkeypatch) -> None:
    client = admin_client(storage, monkeypatch)
    response = client.post("/api/operations/database-backups")
    assert response.status_code == 201, response.text


def test_member_cannot_delete_a_task(storage: Path, monkeypatch) -> None:
    client = member_client(storage, monkeypatch)
    response = client.delete("/api/tasks/missing", params={"cascade": True})
    assert response.status_code == 403, response.text


def test_member_cannot_delete_a_dataset_release(storage: Path, monkeypatch) -> None:
    client = member_client(storage, monkeypatch)
    response = client.delete("/api/dataset-releases/missing", params={"cascade": True})
    assert response.status_code == 403, response.text


def test_member_cannot_publish_a_model(storage: Path, monkeypatch) -> None:
    client = member_client(storage, monkeypatch)
    response = client.post("/api/model-versions/missing/publish")
    assert response.status_code == 403, response.text


def test_member_cannot_import_a_model(storage: Path, monkeypatch) -> None:
    client = member_client(storage, monkeypatch)
    response = client.post(
        "/api/imported-models",
        data={"name": "x", "task_type": "detect"},
        files={"file": ("x.onnx", b"not-a-model", "application/octet-stream")},
    )
    assert response.status_code == 403, response.text


def test_member_cannot_clean_training_cache(storage: Path, monkeypatch) -> None:
    client = member_client(storage, monkeypatch)
    response = client.post("/api/training-resources/cleanup")
    assert response.status_code == 403, response.text


def test_member_cannot_retry_or_resume_training(storage: Path, monkeypatch) -> None:
    client = member_client(storage, monkeypatch)
    retried = client.post(
        "/api/training-runs/missing/retry",
        json={"strategy": "safe", "request_id": "security-test-request-0001"},
    )
    resumed = client.post(
        "/api/training-runs/missing/resume",
        json={"request_id": "security-test-request-0001"},
    )
    recovered = client.post("/api/training-runs/missing/recover-evaluation")
    assert retried.status_code == 403, retried.text
    assert resumed.status_code == 403, resumed.text
    assert recovered.status_code == 403, recovered.text


def test_append_classes_uses_same_session_permission_as_task_update(storage: Path, monkeypatch) -> None:
    monkeypatch.setenv("YOLO_FACTORY_TASK_CONFIG_DIR", str(storage / "task-configs"))
    member = member_client(storage, monkeypatch)
    assert member.post("/api/tasks", json={"id": "security-task", "task_type": "detect", "classes": ["old"]}).status_code == 201
    assert member.patch("/api/tasks/security-task", json={"display_name": "Name"}).status_code == 200
    assert member.patch("/api/tasks/security-task", json={"append_classes": [{"name": "new"}]}).status_code == 200
    anonymous = TestClient(make_app(storage, monkeypatch))
    assert anonymous.patch("/api/tasks/security-task", json={"append_classes": [{"name": "another"}]}).status_code == 401
