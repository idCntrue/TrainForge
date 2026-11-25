from __future__ import annotations

import ipaddress
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from yolo_factory.ai import provider
from yolo_factory.ai.models import AiConnection
from yolo_factory.ai.provider import (
    CapabilityProbe,
    CapabilityResult,
    ProviderError,
    ProviderProbe,
    RemoteModel,
)
from yolo_factory.api.app import create_app
from yolo_factory.registry.database import session_scope

ADMIN = {"username": "admin", "password": "admin123"}


def _patch_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YOLO_FACTORY_AI_ALLOW_PRIVATE", "1")
    monkeypatch.setattr(
        provider,
        "_resolved_addresses",
        lambda hostname: [ipaddress.ip_address("93.184.216.34")],
    )


def make_app(storage: Path, *, auth_enabled: bool = False):
    return create_app(
        storage_root=storage, training_engine="simulation", auth_enabled=auth_enabled
    )


def create_connection(client: TestClient, **overrides):
    payload = {
        "name": "Qwen",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key": "sk-abcdef123456",
        "daily_call_limit": 100,
        "currency": "CNY",
        "input_price_per_million": 2.0,
        "output_price_per_million": 8.0,
    }
    payload.update(overrides)
    return client.post("/api/ai/connections", json=payload)


def test_connection_crud_never_returns_the_key(tmp_path: Path, monkeypatch) -> None:
    _patch_network(monkeypatch)
    client = TestClient(make_app(tmp_path / "storage"))

    created = create_connection(client)
    assert created.status_code == 201, created.text
    body = created.json()
    assert body["api_key_last4"] == "3456"
    assert "api_key" not in body
    assert "api_key_ciphertext" not in body
    assert "sk-abcdef123456" not in created.text

    listed = client.get("/api/ai/connections").json()
    assert [item["id"] for item in listed] == [body["id"]]

    updated = client.patch(
        f"/api/ai/connections/{body['id']}",
        json={"name": "Qwen 主账号", "daily_call_limit": 0, "enabled": False},
    )
    assert updated.status_code == 200
    assert updated.json()["name"] == "Qwen 主账号"
    assert updated.json()["daily_call_limit"] == 0
    assert updated.json()["enabled"] is False

    assert client.delete(f"/api/ai/connections/{body['id']}").status_code == 204
    assert client.get(f"/api/ai/connections/{body['id']}").status_code == 404
    assert client.get("/api/ai/connections").json() == []


def test_key_is_replaceable_but_left_alone_when_blank(tmp_path: Path, monkeypatch) -> None:
    _patch_network(monkeypatch)
    client = TestClient(make_app(tmp_path / "storage"))
    connection = create_connection(client).json()

    kept = client.patch(f"/api/ai/connections/{connection['id']}", json={"api_key": ""})
    assert kept.status_code == 200
    assert kept.json()["api_key_last4"] == "3456"

    replaced = client.patch(
        f"/api/ai/connections/{connection['id']}", json={"api_key": "sk-new-key-9999"}
    )
    assert replaced.status_code == 200
    assert replaced.json()["api_key_last4"] == "9999"
    assert "sk-new-key-9999" not in replaced.text


def test_models_can_be_edited_and_default_must_exist(tmp_path: Path, monkeypatch) -> None:
    _patch_network(monkeypatch)
    client = TestClient(make_app(tmp_path / "storage"))
    connection = create_connection(client).json()

    stored = client.put(
        f"/api/ai/connections/{connection['id']}/models",
        json={
            "models": [
                {"id": "qwen2.5-vl-72b-instruct", "vision": True},
                {"id": "qwen2.5-72b-instruct", "vision": False},
            ]
        },
    )
    assert stored.status_code == 200
    assert [item["id"] for item in stored.json()["models"]] == [
        "qwen2.5-vl-72b-instruct",
        "qwen2.5-72b-instruct",
    ]

    good = client.patch(
        f"/api/ai/connections/{connection['id']}",
        json={"default_model": "qwen2.5-72b-instruct"},
    )
    assert good.status_code == 200
    assert good.json()["default_model"] == "qwen2.5-72b-instruct"

    bad = client.patch(
        f"/api/ai/connections/{connection['id']}",
        json={"default_model": "not-in-list"},
    )
    assert bad.status_code == 422
    assert bad.json()["detail"]["code"] == "unknown_model"


def test_probe_success_stores_models_and_marks_connection(tmp_path: Path, monkeypatch) -> None:
    _patch_network(monkeypatch)
    client = TestClient(make_app(tmp_path / "storage"))
    connection = create_connection(client).json()

    def fake_probe(base_url, api_key, environ, **kwargs):
        assert api_key == "sk-abcdef123456"
        return ProviderProbe(
            base_url=base_url,
            models=[
                RemoteModel(id="qwen2.5-vl-72b-instruct", vision=True),
                RemoteModel(id="qwen2.5-72b-instruct", vision=False),
            ],
            latency_ms=42,
            message="连接成功，发现 2 个模型",
        )

    monkeypatch.setattr(provider, "probe", fake_probe)
    tested = client.post(f"/api/ai/connections/{connection['id']}/test")
    assert tested.status_code == 200, tested.text
    assert tested.json()["latency_ms"] == 42
    assert "sk-abcdef123456" not in tested.text

    refreshed = client.get(f"/api/ai/connections/{connection['id']}").json()
    assert refreshed["default_model"] == "qwen2.5-vl-72b-instruct"
    assert refreshed["last_test"]["status"] == "ok"
    assert refreshed["last_test"]["latency_ms"] == 42
    assert len(refreshed["models"]) == 2


def test_probe_failure_is_recorded_without_leaking_the_key(tmp_path: Path, monkeypatch) -> None:
    _patch_network(monkeypatch)
    client = TestClient(make_app(tmp_path / "storage"))
    connection = create_connection(client).json()

    def fake_probe(base_url, api_key, environ, **kwargs):
        raise ProviderError("unauthorized", "API Key 无效或已过期（401）")

    monkeypatch.setattr(provider, "probe", fake_probe)
    failed = client.post(f"/api/ai/connections/{connection['id']}/test")
    assert failed.status_code == 422
    assert failed.json()["detail"]["code"] == "unauthorized"
    assert "sk-abcdef123456" not in failed.text

    stored = client.get(f"/api/ai/connections/{connection['id']}").json()
    assert stored["last_test"]["status"] == "failed"
    assert "401" in stored["last_test"]["message"]


def test_usage_summary_and_events(tmp_path: Path, monkeypatch) -> None:
    _patch_network(monkeypatch)
    app = make_app(tmp_path / "storage")
    client = TestClient(app)
    connection = create_connection(client).json()

    with session_scope(app.state.registry) as session:
        row = session.get(AiConnection, connection["id"])
        app.state.ai_connections.record_usage(
            user_id="local-operator",
            connection_id=row.id,
            connection_name=row.name,
            model="qwen2.5-vl-72b-instruct",
            input_price_per_million=row.input_price_per_million,
            output_price_per_million=row.output_price_per_million,
            purpose="image_understanding",
            status="success",
            prompt_tokens=1000,
            completion_tokens=500,
            latency_ms=1200,
        )

    summary = client.get("/api/ai/usage/summary?days=7&utc_offset_minutes=480").json()
    assert summary["totals"]["calls"] == 1
    assert summary["totals"]["total_tokens"] == 1500
    assert summary["totals"]["cost_by_currency"]["CNY"] == pytest.approx(0.006)
    assert summary["today"]["calls"] == 1
    assert len(summary["daily"]) == 7
    assert summary["by_connection"][0]["label"] == "Qwen"
    assert summary["by_model"][0]["key"] == "qwen2.5-vl-72b-instruct"

    events = client.get("/api/ai/usage/events").json()
    assert events["total"] == 1
    assert events["items"][0]["purpose"] == "image_understanding"
    assert events["items"][0]["latency_ms"] == 1200

    refreshed = client.get("/api/ai/connections").json()[0]
    assert refreshed["today_calls"] == 1
    assert refreshed["today_tokens"] == 1500


def test_connections_are_private_even_from_the_super_admin(
    tmp_path: Path, monkeypatch
) -> None:
    _patch_network(monkeypatch)
    monkeypatch.setenv("AUTH_FORCE_PASSWORD_CHANGE", "0")
    app = make_app(tmp_path / "storage", auth_enabled=True)
    admin_client = TestClient(app)
    assert admin_client.post("/api/auth/login", json=ADMIN).status_code == 200
    admin_connection = create_connection(admin_client, name="管理员接入").json()

    app.state.auth.create_user(
        username="member1",
        display_name="标注员",
        password="member-pass-1",
        actor=None,
        must_change_password=False,
    )

    member_client = TestClient(app)
    assert member_client.post(
        "/api/auth/login", json={"username": "member1", "password": "member-pass-1"}
    ).status_code == 200

    assert member_client.get("/api/ai/connections").json() == []
    assert member_client.get(f"/api/ai/connections/{admin_connection['id']}").status_code == 404
    assert member_client.patch(
        f"/api/ai/connections/{admin_connection['id']}", json={"name": "x"}
    ).status_code == 404
    assert member_client.delete(
        f"/api/ai/connections/{admin_connection['id']}"
    ).status_code == 404

    member_connection = create_connection(member_client, name="标注员接入").json()
    admin_list = admin_client.get("/api/ai/connections").json()
    assert [item["id"] for item in admin_list] == [admin_connection["id"]]
    assert admin_client.get(
        f"/api/ai/connections/{member_connection['id']}"
    ).status_code == 404

    member_summary = member_client.get("/api/ai/usage/summary").json()
    assert member_summary["totals"]["calls"] == 0
    admin_summary = admin_client.get("/api/ai/usage/summary").json()
    assert admin_summary["totals"]["calls"] == 0


def _mark_models(client, connection_id: str, monkeypatch) -> None:
    def fake_probe(base_url, api_key, environ, **kwargs):
        return ProviderProbe(
            base_url=base_url,
            models=[RemoteModel(id="qwen2.5-vl-72b-instruct", vision=True)],
            latency_ms=10,
            message="连接成功，发现 1 个模型",
        )

    monkeypatch.setattr(provider, "probe", fake_probe)
    assert client.post(f"/api/ai/connections/{connection_id}/test").status_code == 200


def test_capability_probe_stores_results_and_records_usage(
    tmp_path: Path, monkeypatch
) -> None:
    _patch_network(monkeypatch)
    client = TestClient(make_app(tmp_path / "storage"))
    connection = create_connection(client).json()
    _mark_models(client, connection["id"], monkeypatch)

    def fake_caps(**kwargs):
        return CapabilityProbe(
            model=kwargs["model"],
            results={
                "text": CapabilityResult(
                    status="ok",
                    message="实测通过",
                    latency_ms=90,
                    sample="OK",
                    prompt_tokens=10,
                    completion_tokens=2,
                ),
                "vision": CapabilityResult(
                    status="uncertain",
                    message="调用成功但回答与预期不符",
                    latency_ms=140,
                    sample="blue",
                    prompt_tokens=30,
                    completion_tokens=2,
                ),
            },
        )

    monkeypatch.setattr(provider, "probe_capabilities", fake_caps)
    response = client.post(
        f"/api/ai/connections/{connection['id']}/probe", json={}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["results"]["text"]["status"] == "ok"
    assert body["results"]["vision"]["status"] == "uncertain"
    assert body["results"]["vision"]["sample"] == "blue"
    assert body["connection"]["capabilities"]["text"]["at"]

    events = client.get("/api/ai/usage/events").json()
    assert events["total"] == 2
    assert {item["purpose"] for item in events["items"]} == {"capability_probe"}
    assert {item["status"] for item in events["items"]} == {"success", "failed"} or {
        item["status"] for item in events["items"]
    } == {"success"}

    refreshed = client.get(f"/api/ai/connections/{connection['id']}").json()
    assert refreshed["capabilities"]["vision"]["message"] == "调用成功但回答与预期不符"


def test_reasoning_levels_are_saved_and_passed_to_the_probe(
    tmp_path: Path, monkeypatch
) -> None:
    _patch_network(monkeypatch)
    client = TestClient(make_app(tmp_path / "storage"))
    connection = create_connection(client).json()
    _mark_models(client, connection["id"], monkeypatch)

    saved = client.put(
        f"/api/ai/connections/{connection['id']}/models",
        json={
            "models": [
                {
                    "id": "qwen2.5-vl-72b-instruct",
                    "vision": True,
                    "reasoning": {
                        "mode": "effort",
                        "levels": ["low", "medium", "high"],
                        "default": "medium",
                    },
                }
            ]
        },
    )
    assert saved.status_code == 200, saved.text
    model = saved.json()["models"][0]
    assert model["reasoning"]["levels"] == ["low", "medium", "high"]

    captured: dict = {}

    def fake_caps(**kwargs):
        captured.update(kwargs)
        return CapabilityProbe(
            model=kwargs["model"],
            results={
                "text": CapabilityResult(status="ok", message="实测通过", latency_ms=5)
            },
        )

    monkeypatch.setattr(provider, "probe_capabilities", fake_caps)

    bad = client.post(
        f"/api/ai/connections/{connection['id']}/probe",
        json={"checks": ["text"], "level": "ultra"},
    )
    assert bad.status_code == 422
    assert bad.json()["detail"]["code"] == "invalid_reasoning"

    ok = client.post(
        f"/api/ai/connections/{connection['id']}/probe",
        json={"checks": ["text"], "level": "high"},
    )
    assert ok.status_code == 200, ok.text
    assert captured["reasoning"] == ("effort", "high")
    assert ok.json()["level"] == "high"

    default = client.post(
        f"/api/ai/connections/{connection['id']}/probe", json={"checks": ["text"]}
    )
    assert default.json()["level"] == "medium"
    assert captured["reasoning"] == ("effort", "medium")


def test_capability_probe_is_private_too(tmp_path: Path, monkeypatch) -> None:
    _patch_network(monkeypatch)
    monkeypatch.setenv("AUTH_FORCE_PASSWORD_CHANGE", "0")
    app = make_app(tmp_path / "storage", auth_enabled=True)
    admin_client = TestClient(app)
    assert admin_client.post("/api/auth/login", json=ADMIN).status_code == 200
    admin_connection = create_connection(admin_client, name="管理员接入").json()

    app.state.auth.create_user(
        username="member2",
        display_name="标注员",
        password="member-pass-2",
        actor=None,
        must_change_password=False,
    )
    member_client = TestClient(app)
    assert member_client.post(
        "/api/auth/login", json={"username": "member2", "password": "member-pass-2"}
    ).status_code == 200

    response = member_client.post(
        f"/api/ai/connections/{admin_connection['id']}/probe", json={}
    )
    assert response.status_code == 404
