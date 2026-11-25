from __future__ import annotations

import base64
import ipaddress
import json
import os
import socket
import struct
import time
import zlib
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx

_MAX_RESPONSE_BYTES = 2_000_000
_MAX_MODELS = 400
_DEFAULT_PORT = {"https": 443, "http": 80}
_MAX_SAMPLE_CHARS = 160


class ProviderError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class RemoteModel:
    id: str
    vision: bool


@dataclass(frozen=True)
class ProviderProbe:
    base_url: str
    models: list[RemoteModel]
    latency_ms: int
    message: str


@dataclass(frozen=True)
class ApiStyleSpec:
    """How one wire protocol authenticates and where it keeps its endpoints."""

    key: str
    label: str
    calls_path: str
    auth_header: str
    auth_prefix: str
    extra_headers: tuple[tuple[str, str], ...] = ()


# Only protocols the server can actually call are listed. A "custom" endpoint
# still has to speak one of them; what stays free-form is the base URL, the
# model id, and the auth header for gateways that do not use Bearer.
API_STYLES: dict[str, ApiStyleSpec] = {
    "openai_chat": ApiStyleSpec(
        key="openai_chat",
        label="OpenAI Chat Completions 兼容",
        calls_path="/chat/completions",
        auth_header="Authorization",
        auth_prefix="Bearer ",
    ),
    "openai_responses": ApiStyleSpec(
        key="openai_responses",
        label="OpenAI Responses",
        calls_path="/responses",
        auth_header="Authorization",
        auth_prefix="Bearer ",
    ),
    "anthropic_messages": ApiStyleSpec(
        key="anthropic_messages",
        label="Anthropic Messages",
        calls_path="/messages",
        auth_header="x-api-key",
        auth_prefix="",
        extra_headers=(("anthropic-version", "2023-06-01"),),
    ),
}

MODELS_PATH = "/models"


def style_spec(style: str | None) -> ApiStyleSpec:
    return API_STYLES.get((style or "").strip(), API_STYLES["openai_chat"])


def build_headers(
    style: str | None,
    api_key: str,
    auth_header: str | None = None,
    auth_prefix: str | None = None,
) -> dict[str, str]:
    spec = style_spec(style)
    header = (auth_header or "").strip() or spec.auth_header
    prefix = spec.auth_prefix if auth_prefix is None else auth_prefix
    headers = {
        header: f"{prefix}{api_key.strip()}" if prefix else api_key.strip(),
        "Accept": "application/json",
        "User-Agent": "TrainForge/0.2",
    }
    for name, value in spec.extra_headers:
        headers.setdefault(name, value)
    return headers


@dataclass(frozen=True)
class CapabilityResult:
    """Outcome of one real call that exercises text or vision."""

    # "ok" = the channel works and the answer matched, "uncertain" = the call
    # worked but the answer did not match, "failed" = no usable answer.
    status: str
    message: str
    latency_ms: int | None = None
    sample: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error_code: str | None = None


@dataclass(frozen=True)
class CapabilityProbe:
    model: str
    results: dict[str, CapabilityResult]


_VISION_PATTERNS = (
    "-vl",
    "_vl",
    "/vl",
    "vl-",
    "vl_",
    "vision",
    "multimodal",
    "omni",
    "gpt-4o",
    "gpt-4.1",
    "gpt-5",
    "chatgpt-4o",
    "gemini",
    "glm-4v",
    "glm-4.1v",
    "glm-4.5v",
    "llava",
    "pixtral",
    "moondream",
    "internvl",
    "minicpm-v",
    "cogvlm",
    "phi-3.5-vision",
    "phi-4-multimodal",
    "claude-3",
    "claude-4",
    "claude-sonnet",
    "claude-opus",
    "claude-haiku",
    "step-1v",
    "yi-vl",
    "qwen-vl",
    "qwen2.5-vl",
    "qwen3-vl",
    "o3",
    "o4-mini",
)


def looks_like_vision_model(model_id: str) -> bool:
    lowered = model_id.strip().lower()
    return any(pattern in lowered for pattern in _VISION_PATTERNS)


def _allowed_hosts(environ) -> list[str]:
    raw = (environ.get("YOLO_FACTORY_AI_ALLOWED_HOSTS") or "").strip()
    return [item.strip().lower() for item in raw.split(",") if item.strip()]


def _host_in_allowlist(hostname: str, allowlist: list[str]) -> bool:
    for entry in allowlist:
        if entry.startswith("*."):
            suffix = entry[1:]
            if hostname.endswith(suffix) and hostname != suffix[1:]:
                return True
        elif hostname == entry:
            return True
    return False


def _flag(environ, key: str) -> bool:
    return (environ.get(key) or "").strip().lower() in {"1", "true", "yes", "on"}


def _resolved_addresses(hostname: str) -> list[ipaddress._BaseAddress]:
    try:
        infos = socket.getaddrinfo(hostname, None, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise ProviderError("dns_failed", f"无法解析域名 {hostname}：{exc}") from exc
    addresses: list[ipaddress._BaseAddress] = []
    for info in infos:
        raw = info[4][0]
        try:
            address = ipaddress.ip_address(raw.split("%", 1)[0])
        except ValueError:
            continue
        if address not in addresses:
            addresses.append(address)
    if not addresses:
        raise ProviderError("dns_failed", f"域名 {hostname} 没有可用的 IP 地址")
    return addresses


def validate_base_url(raw: str, environ=os.environ) -> str:
    """Reject anything the API server must not be tricked into calling.

    The endpoint is user-supplied while the request comes from the server
    process, so private ranges, non-standard ports and plain HTTP are refused
    unless the deployment explicitly enables them.
    """
    text = (raw or "").strip()
    if not text:
        raise ProviderError("invalid_url", "请填写接口地址")
    if len(text) > 2048:
        raise ProviderError("invalid_url", "接口地址过长")
    parsed = urlsplit(text)
    if parsed.scheme not in ("http", "https"):
        raise ProviderError("invalid_url", "接口地址必须以 https:// 开头")
    if parsed.username or parsed.password:
        raise ProviderError("invalid_url", "接口地址不能包含用户名或密码")
    if parsed.query or parsed.fragment:
        raise ProviderError("invalid_url", "接口地址不能带查询参数或锚点")
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        raise ProviderError("invalid_url", "接口地址缺少域名")
    scheme = parsed.scheme
    allow_http = _flag(environ, "YOLO_FACTORY_AI_ALLOW_HTTP")
    allow_private = _flag(environ, "YOLO_FACTORY_AI_ALLOW_PRIVATE")
    allowlist = _allowed_hosts(environ)
    trusted_host = bool(allowlist) and _host_in_allowlist(hostname, allowlist)

    if scheme == "http" and not (allow_http or trusted_host):
        raise ProviderError(
            "insecure_scheme",
            "为了不把 API Key 明文发到网上，接口地址必须使用 https://；"
            "自建内网模型可让管理员设置 YOLO_FACTORY_AI_ALLOW_HTTP=1",
        )
    port = parsed.port or _DEFAULT_PORT[scheme]
    if port != _DEFAULT_PORT[scheme] and not (allow_private or trusted_host):
        raise ProviderError(
            "nonstandard_port",
            f"仅允许 {_DEFAULT_PORT[scheme]} 端口；自建内网模型可让管理员设置 "
            "YOLO_FACTORY_AI_ALLOW_PRIVATE=1 或把域名加入 YOLO_FACTORY_AI_ALLOWED_HOSTS",
        )

    if not trusted_host:
        for address in _resolved_addresses(hostname):
            if address.is_global:
                continue
            if allow_private:
                continue
            raise ProviderError(
                "private_address",
                f"{hostname} 解析到非公网地址 {address}，已拒绝；"
                "确需连接内网模型时让管理员设置 YOLO_FACTORY_AI_ALLOW_PRIVATE=1",
            )

    path = parsed.path.rstrip("/")
    if path.endswith("/models") or path.endswith("/chat/completions"):
        raise ProviderError(
            "invalid_url", "接口地址请填到 /v1 这一级，不要带 /models 或 /chat/completions"
        )
    normalized = f"{scheme}://{parsed.netloc}{path}"
    return normalized


def _status_error(status_code: int, body: str) -> ProviderError:
    detail = (body or "").strip().replace("\n", " ")
    if len(detail) > 240:
        detail = detail[:240] + "…"
    if status_code == 401:
        return ProviderError("unauthorized", "API Key 无效或已过期（401）")
    if status_code == 403:
        return ProviderError("forbidden", "该 Key 没有访问此接口的权限（403）")
    if status_code == 404:
        return ProviderError(
            "not_found",
            "该地址没有 /models 接口（404），请确认填的是 OpenAI 兼容地址，通常以 /v1 结尾",
        )
    if status_code == 429:
        return ProviderError("rate_limited", "请求过于频繁或额度已用尽（429）")
    if status_code >= 500:
        return ProviderError(
            "server_error", f"服务商返回 {status_code}" + (f"：{detail}" if detail else "")
        )
    return ProviderError(
        "http_error", f"服务商返回 {status_code}" + (f"：{detail}" if detail else "")
    )


def _parse_models(payload: object) -> list[RemoteModel]:
    items: object
    if isinstance(payload, dict):
        items = payload.get("data", payload.get("models", []))
    else:
        items = payload
    if not isinstance(items, list):
        return []
    seen: set[str] = set()
    models: list[RemoteModel] = []
    for item in items:
        if isinstance(item, dict):
            raw_id = item.get("id") or item.get("name") or item.get("model")
        else:
            raw_id = item
        if not isinstance(raw_id, str):
            continue
        model_id = raw_id.strip()
        if not model_id or model_id in seen:
            continue
        if len(model_id) > 200:
            model_id = model_id[:200]
        seen.add(model_id)
        models.append(RemoteModel(id=model_id, vision=looks_like_vision_model(model_id)))
        if len(models) >= _MAX_MODELS:
            break
    return models


def _candidate_bases(base_url: str) -> list[str]:
    bases = [base_url]
    if not base_url.lower().endswith("/v1"):
        bases.append(f"{base_url}/v1")
    return bases


def probe(
    base_url: str,
    api_key: str,
    environ=os.environ,
    client_factory=None,
    style: str = "openai_chat",
    auth_header: str | None = None,
    auth_prefix: str | None = None,
) -> ProviderProbe:
    """List models from an endpoint that speaks one of ``API_STYLES``.

    Raises ``ProviderError`` with a user-facing message; the API key is never
    included in any message or log line.
    """
    validate_base_url(base_url, environ)
    verify = not _flag(environ, "YOLO_FACTORY_AI_INSECURE_TLS")
    headers = build_headers(style, api_key, auth_header, auth_prefix)
    timeout = httpx.Timeout(20.0, connect=8.0)
    last_404: ProviderError | None = None
    started = time.monotonic()
    for candidate in _candidate_bases(base_url):
        validated = validate_base_url(candidate, environ)
        url = f"{validated}{MODELS_PATH}"
        try:
            factory = client_factory or httpx.Client
            with factory(
                timeout=timeout,
                follow_redirects=False,
                verify=verify,
            ) as client:
                response = client.get(url, headers=headers)
        except httpx.TimeoutException as exc:
            raise ProviderError("timeout", "连接超时，请检查地址或网络") from exc
        except httpx.HTTPError as exc:
            raise ProviderError("network_error", f"无法连接：{exc}") from exc
        if len(response.content) > _MAX_RESPONSE_BYTES:
            raise ProviderError("response_too_large", "服务商返回内容过大，已中止")
        if response.status_code == 404 and candidate != _candidate_bases(base_url)[-1]:
            last_404 = _status_error(404, response.text)
            continue
        if response.status_code >= 400:
            raise _status_error(response.status_code, response.text)
        try:
            payload = response.json()
        except json.JSONDecodeError as exc:
            raise ProviderError(
                "invalid_response", "该地址返回的不是 JSON，可能不是 OpenAI 兼容接口"
            ) from exc
        models = _parse_models(payload)
        latency_ms = int((time.monotonic() - started) * 1000)
        message = (
            f"连接成功，发现 {len(models)} 个模型"
            if models
            else "连接成功，但该地址没有返回模型列表（部分服务商不提供 /models）"
        )
        return ProviderProbe(
            base_url=validated, models=models, latency_ms=latency_ms, message=message
        )
    raise last_404 or ProviderError("not_found", "该地址没有 /models 接口（404）")


# --------------------------------------------------------------- capabilities
#
# The capability probe is the only place that actually talks to the model, so
# every claim the UI shows ("text works", "vision works") comes from a real
# request made with the user's own key and model.

_PROBE_TEXT_PROMPT = "Reply with exactly one word: OK"
_PROBE_VISION_PROMPT = "What color is the square in this image? Answer with one word."
_PROBE_MAX_TOKENS = 128


def _png_red_square(size: int = 160, block: int = 80) -> bytes:
    """A tiny deterministic PNG: a red square centred on white.

    Pure Python on purpose — no Pillow dependency in the API image just to
    build a test image.
    """
    top = (size - block) // 2
    rows = bytearray()
    for y in range(size):
        rows.append(0)  # no filter
        inside_row = top <= y < top + block
        for x in range(size):
            if inside_row and top <= x < top + block:
                rows.extend((220, 30, 30))
            else:
                rows.extend((255, 255, 255))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(bytes(rows), 9))
        + chunk(b"IEND", b"")
    )


def _extract_text(style: str, payload: object) -> str:
    if not isinstance(payload, dict):
        return ""
    spec = style_spec(style).key
    if spec == "anthropic_messages":
        parts = payload.get("content")
        if isinstance(parts, list):
            return "".join(
                part.get("text") or ""
                for part in parts
                if isinstance(part, dict) and part.get("type") == "text"
            )
        return ""
    if spec == "openai_responses":
        if isinstance(payload.get("output_text"), str):
            return payload["output_text"]
        out: list[str] = []
        for item in payload.get("output") or []:
            if not isinstance(item, dict):
                continue
            for part in item.get("content") or []:
                if isinstance(part, dict) and part.get("type") in ("output_text", "text"):
                    value = part.get("text")
                    if isinstance(value, str):
                        out.append(value)
        return "".join(out)
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            content = (first.get("message") or {}).get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return "".join(
                    part.get("text") or "" for part in content if isinstance(part, dict)
                )
    return ""


def _extract_usage(style: str, payload: object) -> tuple[int, int]:
    if not isinstance(payload, dict):
        return 0, 0
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return 0, 0
    if style_spec(style).key == "openai_chat":
        return int(usage.get("prompt_tokens") or 0), int(
            usage.get("completion_tokens") or 0
        )
    return int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0)


def _reasoning_fragment(style: str, mode: str, level: str) -> tuple[dict, int | None]:
    """Translate a configured reasoning level into this protocol's field.

    Returns the fields to merge into the request body plus an optional
    ``max_tokens`` floor. Combinations that this server cannot express raise
    ``ProviderError`` instead of being dropped silently by the provider.
    """
    spec = style_spec(style).key
    value = (level or "").strip()
    if not value:
        raise ProviderError("invalid_reasoning", "推理档位不能为空")
    if mode == "effort":
        if spec == "openai_chat":
            return {"reasoning_effort": value}, None
        if spec == "openai_responses":
            return {"reasoning": {"effort": value}}, None
        raise ProviderError(
            "reasoning_unsupported",
            "Anthropic Messages 用「思考预算」而不是档位；请把该模型的推理模式改成预算",
        )
    if mode == "budget":
        if spec == "anthropic_messages":
            try:
                budget = int(value)
            except ValueError as exc:
                raise ProviderError("invalid_reasoning", "思考预算必须是整数 token 数") from exc
            if budget < 1024:
                raise ProviderError("invalid_reasoning", "Anthropic 思考预算至少 1024 tokens")
            # Anthropic requires max_tokens > budget_tokens.
            return {"thinking": {"type": "enabled", "budget_tokens": budget}}, budget + 256
        if spec == "openai_chat":
            try:
                budget = int(value)
            except ValueError as exc:
                raise ProviderError("invalid_reasoning", "思考预算必须是整数 token 数") from exc
            # DashScope/Qwen compatible mode: top-level enable_thinking +
            # thinking_budget. Gateways that do not know these fields may ignore
            # them, which the probe will reveal as "changed nothing".
            return {"enable_thinking": True, "thinking_budget": budget}, None
        raise ProviderError(
            "reasoning_unsupported",
            "OpenAI Responses 暂不支持预算模式；请改用档位（effort）",
        )
    raise ProviderError("invalid_reasoning", "未知的推理模式")


def _request_body(
    style: str,
    model: str,
    prompt: str,
    image_b64: str | None,
    *,
    completion_tokens_key: bool = False,
    reasoning: tuple[str, str] | None = None,
    max_tokens: int = _PROBE_MAX_TOKENS,
    media_type: str = "image/png",
) -> dict:
    spec = style_spec(style).key
    if spec == "anthropic_messages":
        content: list[dict] = []
        if image_b64:
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": image_b64,
                    },
                }
            )
        content.append({"type": "text", "text": prompt})
        body = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": content}],
        }
    elif spec == "openai_responses":
        content = [{"type": "input_text", "text": prompt}]
        if image_b64:
            content.append(
                {
                    "type": "input_image",
                    "image_url": f"data:{media_type};base64,{image_b64}",
                }
            )
        body = {
            "model": model,
            "input": [{"role": "user", "content": content}],
            "max_output_tokens": max_tokens,
        }
    else:
        content = [{"type": "text", "text": prompt}]
        if image_b64:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{media_type};base64,{image_b64}"},
                }
            )
        body = {"model": model, "messages": [{"role": "user", "content": content}]}
        # o1/o3 style models reject max_tokens; the retry below switches the key.
        body["max_completion_tokens" if completion_tokens_key else "max_tokens"] = (
            max_tokens
        )

    if reasoning is not None:
        mode, level = reasoning
        fields, floor = _reasoning_fragment(style, mode, level)
        body.update(fields)
        if floor is not None:
            body["max_tokens"] = max(int(body.get("max_tokens") or 0), floor)
    return body


def _call_once(
    *,
    style: str,
    url: str,
    headers: dict[str, str],
    body: dict,
    environ,
    client_factory,
) -> dict:
    verify = not _flag(environ, "YOLO_FACTORY_AI_INSECURE_TLS")
    request_headers = dict(headers)
    request_headers["Content-Type"] = "application/json"
    timeout = httpx.Timeout(60.0, connect=8.0)
    try:
        factory = client_factory or httpx.Client
        with factory(timeout=timeout, follow_redirects=False, verify=verify) as client:
            response = client.post(url, headers=request_headers, json=body)
    except httpx.TimeoutException as exc:
        raise ProviderError("timeout", "请求超时，模型可能响应太慢") from exc
    except httpx.HTTPError as exc:
        raise ProviderError("network_error", f"无法连接：{exc}") from exc
    if len(response.content) > _MAX_RESPONSE_BYTES:
        raise ProviderError("response_too_large", "服务商返回内容过大，已中止")
    if response.status_code >= 400:
        raise _status_error(response.status_code, response.text)
    try:
        payload = response.json()
    except json.JSONDecodeError as exc:
        raise ProviderError(
            "invalid_response", "服务商返回的不是 JSON，可能接口类型选错了"
        ) from exc
    if not isinstance(payload, dict):
        raise ProviderError("invalid_response", "服务商返回的 JSON 结构无法识别")
    return payload


def _post_chat(
    *,
    style: str,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    image_b64: str | None,
    environ,
    client_factory,
    auth_header: str | None,
    auth_prefix: str | None,
    reasoning: tuple[str, str] | None = None,
    max_tokens: int = _PROBE_MAX_TOKENS,
    media_type: str = "image/png",
) -> tuple[dict, int]:
    """POST one chat turn, following the protocol the endpoint is configured with.

    Tries ``<base>`` then ``<base>/v1`` on 404 (some gateways mount the API one
    level down) and retries once with ``max_completion_tokens`` because OpenAI
    reasoning models reject ``max_tokens``. Raises ``ProviderError``.
    """
    headers = build_headers(style, api_key, auth_header, auth_prefix)
    spec = style_spec(style)
    started = time.monotonic()
    bases = _candidate_bases(base_url)
    last_error: ProviderError | None = None
    payload: dict | None = None
    for index, candidate in enumerate(bases):
        validated = validate_base_url(candidate, environ)
        url = f"{validated}{spec.calls_path}"
        try:
            payload = _call_once(
                style=style,
                url=url,
                headers=headers,
                body=_request_body(
                    style,
                    model,
                    prompt,
                    image_b64,
                    reasoning=reasoning,
                    max_tokens=max_tokens,
                    media_type=media_type,
                ),
                environ=environ,
                client_factory=client_factory,
            )
        except ProviderError as exc:
            if exc.code == "http_error" and spec.key == "openai_chat":
                try:
                    payload = _call_once(
                        style=style,
                        url=url,
                        headers=headers,
                        body=_request_body(
                            style,
                            model,
                            prompt,
                            image_b64,
                            completion_tokens_key=True,
                            reasoning=reasoning,
                            max_tokens=max_tokens,
                            media_type=media_type,
                        ),
                        environ=environ,
                        client_factory=client_factory,
                    )
                except ProviderError as retry_exc:
                    exc = retry_exc
                else:
                    last_error = None
                    break
            if exc.code == "not_found" and index < len(bases) - 1:
                last_error = exc
                continue
            raise exc
        last_error = None
        break
    if payload is None:
        raise last_error or ProviderError("not_found", "该地址找不到对话接口（404）")
    return payload, int((time.monotonic() - started) * 1000)


@dataclass(frozen=True)
class Completion:
    """One finished chat turn: the text plus what it cost to produce."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int


def complete(
    *,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    style: str = "openai_chat",
    image_b64: str | None = None,
    media_type: str = "image/png",
    max_tokens: int = 1200,
    reasoning: tuple[str, str] | None = None,
    auth_header: str | None = None,
    auth_prefix: str | None = None,
    environ=os.environ,
    client_factory=None,
) -> Completion:
    """Send one prompt (optionally with an image) and return its answer.

    Unlike the capability probe this raises on failure — callers such as the
    annotation review surface the provider's message to the user.
    """
    validate_base_url(base_url, environ)
    payload, latency_ms = _post_chat(
        style=style,
        base_url=base_url,
        api_key=api_key,
        model=model,
        prompt=prompt,
        image_b64=image_b64,
        environ=environ,
        client_factory=client_factory,
        auth_header=auth_header,
        auth_prefix=auth_prefix,
        reasoning=reasoning,
        max_tokens=max_tokens,
        media_type=media_type,
    )
    text = _extract_text(style, payload)
    if not text.strip():
        raise ProviderError(
            "empty_response",
            "模型返回了空内容，可能被内容安全策略拦截，或该模型不接受图片输入",
        )
    prompt_tokens, completion_tokens = _extract_usage(style, payload)
    return Completion(
        text=text,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
    )


def _sample(text: str) -> str | None:
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return None
    return cleaned[:_MAX_SAMPLE_CHARS]


def _probe_channel(
    *,
    style: str,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    image_b64: str | None,
    environ,
    client_factory,
    auth_header: str | None,
    auth_prefix: str | None,
    expect: tuple[str, ...],
    reasoning: tuple[str, str] | None = None,
) -> CapabilityResult:
    started = time.monotonic()
    try:
        payload, latency_ms = _post_chat(
            style=style,
            base_url=base_url,
            api_key=api_key,
            model=model,
            prompt=prompt,
            image_b64=image_b64,
            environ=environ,
            client_factory=client_factory,
            auth_header=auth_header,
            auth_prefix=auth_prefix,
            reasoning=reasoning,
        )
    except ProviderError as exc:
        return CapabilityResult(
            status="failed",
            message=exc.message,
            latency_ms=int((time.monotonic() - started) * 1000),
            error_code=exc.code,
        )

    prompt_tokens, completion_tokens = _extract_usage(style, payload)
    text = _extract_text(style, payload)
    sample = _sample(text)
    if not text.strip():
        return CapabilityResult(
            status="failed",
            message="模型返回了空内容，可能被内容安全策略拦截，或该模型不支持这种输入",
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            error_code="empty_response",
        )
    lowered = text.lower()
    if any(token in lowered for token in expect):
        return CapabilityResult(
            status="ok",
            message="实测通过",
            latency_ms=latency_ms,
            sample=sample,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
    return CapabilityResult(
        status="uncertain",
        message="调用成功但回答与预期不符，请人工看回显判断",
        latency_ms=latency_ms,
        sample=sample,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )


def probe_capabilities(
    *,
    base_url: str,
    api_key: str,
    model: str,
    style: str = "openai_chat",
    checks: tuple[str, ...] = ("text", "vision"),
    reasoning: tuple[str, str] | None = None,
    auth_header: str | None = None,
    auth_prefix: str | None = None,
    environ=os.environ,
    client_factory=None,
) -> CapabilityProbe:
    """Make one real text call and one real image call, and report each.

    Vision is checked by sending a generated white PNG with a red square and
    asking for the colour. A call that succeeds but answers something else is
    reported as ``uncertain``, never silently counted as a pass.
    """
    validate_base_url(base_url, environ)
    png = _png_red_square()
    image_b64 = base64.b64encode(png).decode("ascii")
    results: dict[str, CapabilityResult] = {}
    if "text" in checks:
        results["text"] = _probe_channel(
            style=style,
            base_url=base_url,
            api_key=api_key,
            model=model,
            prompt=_PROBE_TEXT_PROMPT,
            image_b64=None,
            environ=environ,
            client_factory=client_factory,
            auth_header=auth_header,
            auth_prefix=auth_prefix,
            expect=("ok", "okay", "好"),
            reasoning=reasoning,
        )
    if "vision" in checks:
        results["vision"] = _probe_channel(
            style=style,
            base_url=base_url,
            api_key=api_key,
            model=model,
            prompt=_PROBE_VISION_PROMPT,
            image_b64=image_b64,
            environ=environ,
            client_factory=client_factory,
            auth_header=auth_header,
            auth_prefix=auth_prefix,
            expect=("red", "红"),
            reasoning=reasoning,
        )
    return CapabilityProbe(model=model, results=results)
