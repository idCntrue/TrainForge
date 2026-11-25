from __future__ import annotations

import ipaddress
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from yolo_factory.ai import provider
from yolo_factory.ai.models import AiConnection
from yolo_factory.api.app import create_app
from yolo_factory.feedback.service import LOCAL_ACTOR_ID
from yolo_factory.registry.database import create_registry, session_scope
from yolo_factory.registry.models import FrameAsset, FrameBatch, Task, VideoAsset, VideoCollection


def _patch_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YOLO_FACTORY_AI_ALLOW_PRIVATE", "1")
    monkeypatch.setattr(
        provider,
        "_resolved_addresses",
        lambda hostname: [ipaddress.ip_address("93.184.216.34")],
    )


def _storage(tmp_path: Path) -> Path:
    storage = tmp_path / "storage"
    image = storage / "frames" / "frame.jpg"
    image.parent.mkdir(parents=True)
    Image.new("RGB", (640, 480), "white").save(image)
    registry = create_registry(storage / "registry" / "factory.db")
    with session_scope(registry) as session:
        session.add(Task(id="inspection", task_type="detect", annotation_format="yolo-detect", classes_json=json.dumps(["door", "person"])))
        session.add(VideoCollection(id="collection", task_id="inspection"))
    with session_scope(registry) as session:
        session.add(VideoAsset(id="video", collection_id="collection", original_name="video.mp4", stored_path="raw/video.mp4", sha256="a" * 64, size_bytes=1))
        session.add(FrameBatch(id="batch", collection_id="collection", manifest_path="frames/manifest.yaml"))
    with session_scope(registry) as session:
        session.add(FrameAsset(id="frame", batch_id="batch", video_id="video", stored_path=str(image), sha256="b" * 64, timestamp_ms=0, frame_index=0, status="selected"))
    return storage


def _app(storage: Path):
    return TestClient(create_app(storage_root=storage, task_config_dir=storage.parent / "empty-task-configs", training_engine="simulation"))


def _connection(client: TestClient, **overrides) -> dict:
    payload = {
        "name": "视觉模型",
        "base_url": "https://example.com/v1",
        "api_key": "sk-review-key-1234",
        "daily_call_limit": 100,
    }
    payload.update(overrides)
    response = client.post("/api/ai/connections", json=payload)
    assert response.status_code == 201, response.text
    connection = response.json()
    models = client.put(
        f"/api/ai/connections/{connection['id']}/models",
        json={
            "models": [
                {
                    "id": "vision-pro",
                    "vision": True,
                    "reasoning": {"mode": "effort", "levels": ["low", "high"], "default": "high"},
                }
            ]
        },
    )
    assert models.status_code == 200, models.text
    assert client.patch(
        f"/api/ai/connections/{connection['id']}", json={"default_model": "vision-pro"}
    ).status_code == 200
    return connection


def _add_shape(client: TestClient) -> str:
    client.post("/api/annotation-images/sync", json={"task_id": "inspection"})
    created = client.post(
        "/api/annotation-images/frame/shapes",
        json={
            "revision": 0,
            "class_id": 0,
            "class_name": "door",
            "shape_type": "box",
            "coordinates": [0.5, 0.5, 0.3, 0.4],
            "source": "manual",
        },
    )
    assert created.status_code == 201, created.text
    return created.json()["shapes"][0]["id"]


def _answer(**overrides) -> provider.Completion:
    payload = {
        "verdict": "suspect",
        "summary": "右侧疑似漏标一个门",
        "findings": [
            {"kind": "missing", "ref": None, "message": "右侧有一个门没有框", "confidence": 0.7},
            {"kind": "wrong_class", "ref": "S1", "expected_class": "person", "message": "S1 更像是人", "confidence": 0.6},
        ],
    }
    payload.update(overrides)
    return provider.Completion(
        text=json.dumps(payload, ensure_ascii=False),
        prompt_tokens=1180,
        completion_tokens=96,
        latency_ms=840,
    )


def test_review_stores_findings_and_records_usage(tmp_path: Path, monkeypatch) -> None:
    _patch_network(monkeypatch)
    storage = _storage(tmp_path)
    captured: dict = {}

    def fake_complete(**kwargs):
        captured.update(kwargs)
        return _answer()

    monkeypatch.setattr(provider, "complete", fake_complete)

    with _app(storage) as client:
        connection = _connection(client)
        shape_id = _add_shape(client)

        response = client.post("/api/annotation-images/frame/ai-review", json={})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["verdict"] == "suspect"
        assert body["findings"][0]["shape_id"] is None
        assert body["findings"][1]["shape_id"] == shape_id
        assert body["model"] == "vision-pro"
        assert body["level"] == "high"
        assert body["prompt_tokens"] == 1180
        assert body["connection_id"] == connection["id"]

        assert captured["reasoning"] == ("effort", "high")
        assert captured["image_b64"]
        assert "S1 类别=door" in captured["prompt"]
        assert "允许的类别" in captured["prompt"]

        latest = client.get("/api/annotation-images/frame/ai-review")
        assert latest.status_code == 200
        assert latest.json()["id"] == body["id"]

        events = client.get("/api/ai/usage/events").json()["items"]
        assert events[0]["purpose"] == "annotation_assist"
        assert events[0]["status"] == "success"


def test_invalid_model_output_is_not_saved_as_a_review(tmp_path: Path, monkeypatch) -> None:
    _patch_network(monkeypatch)
    storage = _storage(tmp_path)
    monkeypatch.setattr(
        provider,
        "complete",
        lambda **kwargs: provider.Completion(
            text="我觉得没问题", prompt_tokens=900, completion_tokens=20, latency_ms=500
        ),
    )
    with _app(storage) as client:
        _connection(client)
        _add_shape(client)
        response = client.post("/api/annotation-images/frame/ai-review", json={})
        assert response.status_code == 422, response.text
        assert response.json()["detail"]["code"] == "invalid_output"
        assert client.get("/api/annotation-images/frame/ai-review").json() is None
        events = client.get("/api/ai/usage/events").json()["items"]
        assert events[0]["status"] == "failed"
        assert events[0]["error_code"] == "invalid_output"


def test_daily_limit_blocks_the_second_review(tmp_path: Path, monkeypatch) -> None:
    _patch_network(monkeypatch)
    storage = _storage(tmp_path)
    monkeypatch.setattr(provider, "complete", lambda **kwargs: _answer())
    with _app(storage) as client:
        _connection(client, daily_call_limit=1)
        _add_shape(client)
        first = client.post("/api/annotation-images/frame/ai-review", json={})
        assert first.status_code == 200, first.text
        second = client.post("/api/annotation-images/frame/ai-review", json={})
        assert second.status_code == 429, second.text
        assert second.json()["detail"]["code"] == "quota_exceeded"


def test_disabled_and_other_users_connections_are_refused(tmp_path: Path, monkeypatch) -> None:
    _patch_network(monkeypatch)
    storage = _storage(tmp_path)
    monkeypatch.setattr(provider, "complete", lambda **kwargs: _answer())
    with _app(storage) as client:
        connection = _connection(client)
        _add_shape(client)

        foreign = AiConnection(
            id="ai-foreign",
            user_id="someone-else",
            name="别人的",
            base_url="https://example.com/v1",
            api_key_ciphertext="x",
            api_key_last4="0000",
            models_json='[{"id": "vision-pro", "vision": true}]',
            default_model="vision-pro",
        )
        registry = create_registry(storage / "registry" / "factory.db")
        with session_scope(registry) as session:
            session.add(foreign)

        foreign_response = client.post(
            "/api/annotation-images/frame/ai-review",
            json={"connection_id": "ai-foreign"},
        )
        assert foreign_response.status_code == 404

        assert client.patch(
            f"/api/ai/connections/{connection['id']}", json={"enabled": False}
        ).status_code == 200
        disabled = client.post(
            "/api/annotation-images/frame/ai-review",
            json={"connection_id": connection["id"]},
        )
        assert disabled.status_code == 422
        assert disabled.json()["detail"]["code"] == "disabled"


def test_provider_failure_is_reported_without_saving_a_review(tmp_path: Path, monkeypatch) -> None:
    _patch_network(monkeypatch)
    storage = _storage(tmp_path)

    def failing(**kwargs):
        raise provider.ProviderError("unauthorized", "API Key 无效或已过期（401）")

    monkeypatch.setattr(provider, "complete", failing)
    with _app(storage) as client:
        _connection(client)
        _add_shape(client)
        response = client.post("/api/annotation-images/frame/ai-review", json={})
        assert response.status_code == 502, response.text
        assert response.json()["detail"]["code"] == "unauthorized"
        assert client.get("/api/annotation-images/frame/ai-review").json() is None
        events = client.get("/api/ai/usage/events").json()["items"]
        assert events[0]["status"] == "failed"
