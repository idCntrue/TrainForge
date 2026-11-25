from __future__ import annotations

import base64
import ipaddress
import json

import httpx
import pytest

from yolo_factory.ai import provider

PUBLIC = [ipaddress.ip_address("93.184.216.34")]


def _fake_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(provider, "_resolved_addresses", lambda hostname: PUBLIC)


def _client_factory(handler):
    def factory(**kwargs):
        kwargs.pop("verify", None)
        return httpx.Client(transport=httpx.MockTransport(handler), **kwargs)

    return factory


def _vision_png_is_valid() -> bool:
    png = provider._png_red_square()
    return (
        png.startswith(b"\x89PNG\r\n\x1a\n")
        and b"IHDR" in png[:32]
        and png.endswith(b"IEND\xaeB`\x82")
        and len(png) < 10_000
    )


def test_generated_probe_image_is_a_small_png() -> None:
    assert _vision_png_is_valid()


def test_headers_follow_the_protocol() -> None:
    chat = provider.build_headers("openai_chat", "sk-1")
    assert chat["Authorization"] == "Bearer sk-1"

    anthropic = provider.build_headers("anthropic_messages", "sk-ant")
    assert anthropic["x-api-key"] == "sk-ant"
    assert anthropic["anthropic-version"] == "2023-06-01"
    assert "Authorization" not in anthropic

    custom = provider.build_headers(
        "openai_chat", "sk-2", auth_header="api-key", auth_prefix=""
    )
    assert custom["api-key"] == "sk-2"
    assert "Authorization" not in custom


def test_text_and_vision_bodies_match_each_protocol() -> None:
    chat_text = provider._request_body("openai_chat", "m", "hi", None)
    assert chat_text["messages"][0]["content"] == [{"type": "text", "text": "hi"}]

    chat_vision = provider._request_body("openai_chat", "m", "hi", "QUJD")
    parts = chat_vision["messages"][0]["content"]
    assert parts[1]["image_url"]["url"] == "data:image/png;base64,QUJD"

    responses = provider._request_body("openai_responses", "m", "hi", "QUJD")
    assert responses["input"][0]["content"][1]["type"] == "input_image"
    assert responses["max_output_tokens"] == 128

    anthropic = provider._request_body("anthropic_messages", "m", "hi", "QUJD")
    content = anthropic["messages"][0]["content"]
    assert content[0]["type"] == "image"
    assert content[0]["source"]["data"] == "QUJD"
    assert content[1] == {"type": "text", "text": "hi"}


def test_reasoning_maps_only_where_the_protocol_supports_it() -> None:
    chat = provider._request_body(
        "openai_chat", "m", "hi", None, reasoning=("effort", "high")
    )
    assert chat["reasoning_effort"] == "high"

    responses = provider._request_body(
        "openai_responses", "m", "hi", None, reasoning=("effort", "low")
    )
    assert responses["reasoning"] == {"effort": "low"}

    anthropic = provider._request_body(
        "anthropic_messages", "m", "hi", None, reasoning=("budget", "2048")
    )
    assert anthropic["thinking"] == {"type": "enabled", "budget_tokens": 2048}
    # Anthropic requires max_tokens > budget_tokens.
    assert anthropic["max_tokens"] > 2048

    with pytest.raises(provider.ProviderError) as error:
        provider._request_body(
            "anthropic_messages", "m", "hi", None, reasoning=("effort", "high")
        )
    assert error.value.code == "reasoning_unsupported"

    with pytest.raises(provider.ProviderError) as error:
        provider._request_body(
            "openai_responses", "m", "hi", None, reasoning=("budget", "2048")
        )
    assert error.value.code == "reasoning_unsupported"


def test_capability_probe_measures_a_real_text_and_vision_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_dns(monkeypatch)
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        parts = body["messages"][0]["content"]
        has_image = any(part.get("type") == "image_url" for part in parts)
        seen.append({"path": request.url.path, "image": has_image})
        answer = "red" if has_image else "OK"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": answer}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3},
            },
        )

    result = provider.probe_capabilities(
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="qwen2.5-vl-7b-instruct",
        environ={},
        client_factory=_client_factory(handler),
    )
    assert result.results["text"].status == "ok"
    assert result.results["vision"].status == "ok"
    assert result.results["vision"].prompt_tokens == 12
    assert [entry["image"] for entry in seen] == [False, True]
    assert {entry["path"] for entry in seen} == {"/v1/chat/completions"}


def test_capability_probe_uses_anthropic_wire_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_dns(monkeypatch)
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(
            {
                "key": request.headers.get("x-api-key"),
                "version": request.headers.get("anthropic-version"),
                "path": request.url.path,
                "body": json.loads(request.content),
            }
        )
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "red"}],
                "usage": {"input_tokens": 20, "output_tokens": 2},
            },
        )

    result = provider.probe_capabilities(
        base_url="https://api.anthropic.com/v1",
        api_key="sk-ant-test",
        model="claude-sonnet-4-5",
        style="anthropic_messages",
        checks=("vision",),
        environ={},
        client_factory=_client_factory(handler),
    )
    assert result.results["vision"].status == "ok"
    assert seen[0]["key"] == "sk-ant-test"
    assert seen[0]["version"] == "2023-06-01"
    assert seen[0]["path"] == "/v1/messages"
    image = seen[0]["body"]["messages"][0]["content"][0]
    assert image["type"] == "image"
    assert base64.b64decode(image["source"]["data"])[:8] == b"\x89PNG\r\n\x1a\n"


def test_uncertain_answer_is_not_counted_as_a_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_dns(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "I cannot help with that"}}]},
        )

    result = provider.probe_capabilities(
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="m",
        checks=("vision",),
        environ={},
        client_factory=_client_factory(handler),
    )
    assert result.results["vision"].status == "uncertain"
    assert result.results["vision"].sample == "I cannot help with that"


def test_capability_probe_falls_back_to_v1_and_never_leaks_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_dns(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/chat/completions":
            return httpx.Response(404, text="not found")
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "OK"}}]}
        )

    result = provider.probe_capabilities(
        base_url="https://api.example.com",
        api_key="sk-secret-123",
        model="m",
        checks=("text",),
        environ={},
        client_factory=_client_factory(handler),
    )
    assert result.results["text"].status == "ok"

    def failing(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="bad key")

    failed = provider.probe_capabilities(
        base_url="https://api.example.com/v1",
        api_key="sk-secret-123",
        model="m",
        checks=("text",),
        environ={},
        client_factory=_client_factory(failing),
    )
    assert failed.results["text"].status == "failed"
    assert failed.results["text"].error_code == "unauthorized"
    assert "sk-secret-123" not in failed.results["text"].message


def test_openai_reasoning_model_retries_with_max_completion_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_dns(monkeypatch)
    attempts: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        attempts.append(body)
        if "max_tokens" in body:
            return httpx.Response(
                400, text="Unsupported parameter: 'max_tokens' is not supported"
            )
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "OK"}}]}
        )

    result = provider.probe_capabilities(
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="o3",
        checks=("text",),
        environ={},
        client_factory=_client_factory(handler),
    )
    assert result.results["text"].status == "ok"
    assert "max_tokens" in attempts[0]
    assert "max_completion_tokens" in attempts[1]


def test_complete_sends_one_turn_with_a_jpeg_and_reports_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_dns(monkeypatch)
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"verdict":"ok","findings":[]}'}}],
                "usage": {"prompt_tokens": 1180, "completion_tokens": 24},
            },
        )

    result = provider.complete(
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="vision-pro",
        prompt="review this frame",
        image_b64="QUJD",
        media_type="image/jpeg",
        max_tokens=900,
        environ={},
        client_factory=_client_factory(handler),
    )
    assert result.text.startswith('{"verdict"')
    assert (result.prompt_tokens, result.completion_tokens) == (1180, 24)
    parts = seen["body"]["messages"][0]["content"]
    assert parts[0] == {"type": "text", "text": "review this frame"}
    assert parts[1]["image_url"]["url"] == "data:image/jpeg;base64,QUJD"
    assert seen["body"]["max_tokens"] == 900


def test_complete_reports_an_empty_answer_as_a_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_dns(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": ""}}]})

    with pytest.raises(provider.ProviderError) as error:
        provider.complete(
            base_url="https://api.example.com/v1",
            api_key="sk-test",
            model="vision-pro",
            prompt="review",
            environ={},
            client_factory=_client_factory(handler),
        )
    assert error.value.code == "empty_response"
