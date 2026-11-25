from __future__ import annotations

import ipaddress

import httpx
import pytest

from yolo_factory.ai import provider
from yolo_factory.ai.provider import ProviderError, looks_like_vision_model

PUBLIC = [ipaddress.ip_address("93.184.216.34")]


def _fake_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(provider, "_resolved_addresses", lambda hostname: PUBLIC)


def test_vision_model_heuristic() -> None:
    assert looks_like_vision_model("qwen2.5-vl-72b-instruct")
    assert looks_like_vision_model("gpt-4o")
    assert looks_like_vision_model("gemini-2.5-pro")
    assert looks_like_vision_model("glm-4.5v")
    assert not looks_like_vision_model("gpt-3.5-turbo")
    assert not looks_like_vision_model("deepseek-chat")


def test_requires_https(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_dns(monkeypatch)
    with pytest.raises(ProviderError) as error:
        provider.validate_base_url("http://api.example.com/v1", environ={})
    assert error.value.code == "insecure_scheme"


def test_rejects_userinfo_and_query(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_dns(monkeypatch)
    for raw in (
        "https://user:pass@api.example.com/v1",
        "https://api.example.com/v1?key=1",
        "https://api.example.com/v1#frag",
    ):
        with pytest.raises(ProviderError):
            provider.validate_base_url(raw, environ={})


def test_rejects_private_address_unless_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        provider, "_resolved_addresses", lambda hostname: [ipaddress.ip_address("10.0.0.5")]
    )
    with pytest.raises(ProviderError) as error:
        provider.validate_base_url("https://model.internal/v1", environ={})
    assert error.value.code == "private_address"
    validated = provider.validate_base_url(
        "https://model.internal/v1", environ={"YOLO_FACTORY_AI_ALLOW_PRIVATE": "1"}
    )
    assert validated == "https://model.internal/v1"


def test_rejects_nonstandard_port(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_dns(monkeypatch)
    with pytest.raises(ProviderError) as error:
        provider.validate_base_url("https://api.example.com:8443/v1", environ={})
    assert error.value.code == "nonstandard_port"
    allowed = provider.validate_base_url(
        "https://api.example.com:8443/v1",
        environ={"YOLO_FACTORY_AI_ALLOW_PRIVATE": "1"},
    )
    assert allowed == "https://api.example.com:8443/v1"


def test_allowlisted_host_bypasses_network_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_dns(monkeypatch)
    validated = provider.validate_base_url(
        "http://model.lan:8080/v1",
        environ={"YOLO_FACTORY_AI_ALLOWED_HOSTS": "*.lan"},
    )
    assert validated == "http://model.lan:8080/v1"


def test_rejects_endpoint_suffix(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_dns(monkeypatch)
    with pytest.raises(ProviderError) as error:
        provider.validate_base_url("https://api.example.com/v1/chat/completions", environ={})
    assert error.value.code == "invalid_url"


def _client_factory(handler):
    def factory(**kwargs):
        kwargs.pop("verify", None)
        return httpx.Client(transport=httpx.MockTransport(handler), **kwargs)

    return factory


def test_probe_parses_models_and_marks_vision(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_dns(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer sk-test"
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "qwen2.5-vl-7b-instruct"},
                    {"id": "deepseek-chat"},
                    {"id": "deepseek-chat"},
                ]
            },
        )

    result = provider.probe(
        "https://api.example.com/v1", "sk-test", environ={}, client_factory=_client_factory(handler)
    )
    assert result.base_url == "https://api.example.com/v1"
    assert [model.id for model in result.models] == [
        "qwen2.5-vl-7b-instruct",
        "deepseek-chat",
    ]
    assert result.models[0].vision is True
    assert result.models[1].vision is False


def test_probe_falls_back_to_v1(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_dns(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/models":
            return httpx.Response(404, text="not found")
        return httpx.Response(200, json={"data": [{"id": "gpt-4o"}]})

    result = provider.probe(
        "https://api.example.com", "sk-test", environ={}, client_factory=_client_factory(handler)
    )
    assert result.base_url == "https://api.example.com/v1"
    assert result.models[0].id == "gpt-4o"


def test_probe_maps_auth_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_dns(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="bad key")

    with pytest.raises(ProviderError) as error:
        provider.probe(
            "https://api.example.com/v1",
            "sk-test",
            environ={},
            client_factory=_client_factory(handler),
        )
    assert error.value.code == "unauthorized"
    assert "sk-test" not in error.value.message
