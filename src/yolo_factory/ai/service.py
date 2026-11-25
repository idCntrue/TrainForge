from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, time, timedelta, timezone
from pathlib import Path

from sqlalchemy import func, select

from yolo_factory.ai import provider
from yolo_factory.ai.crypto import SecretBox, SecretBoxError, last_four
from yolo_factory.ai.models import AiConnection, AiUsageEvent
from yolo_factory.ai.schemas import (
    AiModelEntry,
    AiUsageBucket,
    AiUsageDaily,
    AiUsageEventResponse,
    AiUsageTotals,
)
from yolo_factory.registry.database import Registry, session_scope

MAX_SUMMARY_EVENTS = 200_000
DEFAULT_CURRENCY = "CNY"


class AiConnectionError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _local_date(value: datetime, offset_minutes: int):
    return (as_utc(value) + timedelta(minutes=offset_minutes)).date()


def _local_day_start_utc(offset_minutes: int, *, days_ago: int = 0) -> datetime:
    local_now = datetime.now(timezone.utc) + timedelta(minutes=offset_minutes)
    local_day = local_now.date() - timedelta(days=days_ago)
    local_midnight = datetime.combine(local_day, time.min, tzinfo=timezone.utc)
    return local_midnight - timedelta(minutes=offset_minutes)


def _parse_models(raw: str | None) -> list[AiModelEntry]:
    if not raw:
        return []
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, list):
        return []
    models: list[AiModelEntry] = []
    for item in payload:
        if isinstance(item, str):
            models.append(AiModelEntry(id=item, vision=False))
        elif isinstance(item, dict) and isinstance(item.get("id"), str):
            models.append(
                AiModelEntry(
                    id=item["id"],
                    vision=bool(item.get("vision", False)),
                    reasoning=item.get("reasoning"),
                )
            )
    return models


REASONING_MODES = ("none", "effort", "budget")


def _normalized_model(item: AiModelEntry) -> AiModelEntry:
    """Keep only reasoning settings the server can actually send."""
    reasoning = item.reasoning
    if reasoning is None:
        return item
    mode = (reasoning.mode or "none").strip()
    if mode not in REASONING_MODES:
        raise AiConnectionError("invalid_reasoning", f"未知的推理模式：{mode}")
    levels: list[str] = []
    for raw in reasoning.levels:
        value = str(raw).strip()
        if value and value not in levels:
            levels.append(value[:32])
    levels = levels[:16]
    default = (reasoning.default or "").strip() or None
    if default is not None and levels and default not in levels:
        default = None
    return AiModelEntry(
        id=item.id,
        vision=item.vision,
        reasoning={"mode": mode, "levels": levels, "default": default}
        if mode != "none"
        else None,
    )


def _dump_models(models: list[AiModelEntry]) -> str:
    payload = []
    for item in models:
        entry: dict = {"id": item.id, "vision": item.vision}
        if item.reasoning is not None and item.reasoning.mode != "none":
            entry["reasoning"] = {
                "mode": item.reasoning.mode,
                "levels": item.reasoning.levels,
                "default": item.reasoning.default,
            }
        payload.append(entry)
    return json.dumps(payload, ensure_ascii=False)


def estimate_cost(
    price_in: float | None, price_out: float | None, prompt_tokens: int, completion_tokens: int
) -> float | None:
    if price_in is None and price_out is None:
        return None
    cost = (prompt_tokens / 1_000_000.0) * (price_in or 0.0)
    cost += (completion_tokens / 1_000_000.0) * (price_out or 0.0)
    return round(cost, 8)


def _parse_capabilities(raw: str | None) -> dict[str, dict]:
    if not raw:
        return {}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    if not isinstance(payload, dict):
        return {}
    return {str(key): value for key, value in payload.items() if isinstance(value, dict)}


def _empty_totals() -> AiUsageTotals:
    return AiUsageTotals()


def _add_cost(bucket: dict[str, float], currency: str, amount: float | None) -> None:
    if amount is None:
        return
    bucket[currency] = round(bucket.get(currency, 0.0) + amount, 8)


class AiConnectionService:
    def __init__(
        self,
        registry: Registry,
        secret_box: SecretBox,
        environ=os.environ,
    ) -> None:
        self._registry = registry
        self._secret_box = secret_box
        self._environ = environ

    # ------------------------------------------------------------ ownership
    def _normalized_style(self, raw: str | None) -> str:
        style = (raw or "").strip() or "openai_chat"
        if style not in provider.API_STYLES:
            raise AiConnectionError(
                "invalid_style",
                "接口类型只能是 openai_chat、openai_responses 或 anthropic_messages",
            )
        return style

    @staticmethod
    def _optional_text(raw: str | None) -> str | None:
        text = (raw or "").strip()
        return text or None

    def _validated_base_url(self, raw: str) -> str:
        try:
            return provider.validate_base_url(raw, self._environ)
        except provider.ProviderError as exc:
            raise AiConnectionError(exc.code, exc.message) from exc

    def _owned(self, session, connection_id: str, user_id: str) -> AiConnection:
        connection = session.get(AiConnection, connection_id)
        if connection is None or connection.user_id != user_id:
            # Deliberately indistinguishable from a missing row: even a super
            # admin cannot probe whether somebody else's connection exists.
            raise AiConnectionError("not_found", "接入点不存在")
        return connection

    def _today_stats(self, user_id: str, offset_minutes: int) -> dict[str, dict]:
        start = _local_day_start_utc(offset_minutes)
        stats: dict[str, dict] = {}
        with session_scope(self._registry) as session:
            rows = session.execute(
                select(
                    AiUsageEvent.connection_id,
                    func.count(AiUsageEvent.id),
                    func.coalesce(func.sum(AiUsageEvent.total_tokens), 0),
                )
                .where(
                    AiUsageEvent.user_id == user_id,
                    AiUsageEvent.created_at >= start,
                )
                .group_by(AiUsageEvent.connection_id)
            ).all()
            costs = session.execute(
                select(
                    AiUsageEvent.connection_id,
                    AiUsageEvent.currency,
                    func.sum(AiUsageEvent.estimated_cost),
                )
                .where(
                    AiUsageEvent.user_id == user_id,
                    AiUsageEvent.created_at >= start,
                    AiUsageEvent.estimated_cost.is_not(None),
                )
                .group_by(AiUsageEvent.connection_id, AiUsageEvent.currency)
            ).all()
        for connection_id, calls, tokens in rows:
            stats.setdefault(connection_id, {"calls": 0, "tokens": 0, "cost": 0.0})
            stats[connection_id]["calls"] = int(calls or 0)
            stats[connection_id]["tokens"] = int(tokens or 0)
        for connection_id, _currency, cost in costs:
            entry = stats.setdefault(connection_id, {"calls": 0, "tokens": 0, "cost": 0.0})
            entry["cost"] = round(entry.get("cost", 0.0) + float(cost or 0.0), 8)
        return stats

    def _serialize(self, connection: AiConnection, today: dict | None) -> dict:
        last_test = None
        if connection.last_test_status:
            last_test = {
                "status": connection.last_test_status,
                "message": connection.last_test_message or "",
                "at": as_utc(connection.last_test_at),
                "latency_ms": connection.last_test_latency_ms,
            }
        stats = today or {}
        has_cost = (
            connection.input_price_per_million is not None
            or connection.output_price_per_million is not None
        )
        return {
            "id": connection.id,
            "name": connection.name,
            "base_url": connection.base_url,
            "api_key_last4": connection.api_key_last4,
            "api_style": connection.api_style or "openai_chat",
            "auth_header": connection.auth_header,
            "auth_prefix": connection.auth_prefix,
            "default_model": connection.default_model,
            "models": [item.model_dump() for item in _parse_models(connection.models_json)],
            "capabilities": _parse_capabilities(connection.capabilities_json),
            "enabled": connection.enabled,
            "daily_call_limit": connection.daily_call_limit,
            "currency": connection.currency,
            "input_price_per_million": connection.input_price_per_million,
            "output_price_per_million": connection.output_price_per_million,
            "last_test": last_test,
            "last_used_at": as_utc(connection.last_used_at),
            "created_at": as_utc(connection.created_at),
            "updated_at": as_utc(connection.updated_at),
            "today_calls": int(stats.get("calls", 0)),
            "today_tokens": int(stats.get("tokens", 0)),
            "today_cost": stats.get("cost") if has_cost else None,
        }

    # ------------------------------------------------------------ CRUD
    def list_connections(self, user_id: str, offset_minutes: int = 480) -> list[dict]:
        today = self._today_stats(user_id, offset_minutes)
        with session_scope(self._registry) as session:
            rows = session.scalars(
                select(AiConnection)
                .where(AiConnection.user_id == user_id)
                .order_by(AiConnection.updated_at.desc())
            ).all()
            return [self._serialize(row, today.get(row.id)) for row in rows]

    def get_connection(self, connection_id: str, user_id: str, offset_minutes: int = 480) -> dict:
        today = self._today_stats(user_id, offset_minutes)
        with session_scope(self._registry) as session:
            connection = self._owned(session, connection_id, user_id)
            return self._serialize(connection, today.get(connection.id))

    def create_connection(self, user_id: str, payload) -> dict:
        name = payload.name.strip()
        if not name:
            raise AiConnectionError("invalid_name", "请填写接入点名称")
        base_url = self._validated_base_url(payload.base_url)
        api_key = payload.api_key.strip()
        if not api_key:
            raise AiConnectionError("missing_key", "请填写 API Key")
        api_style = self._normalized_style(payload.api_style)
        now = datetime.now(timezone.utc)
        connection = AiConnection(
            id=f"ai-{uuid.uuid4().hex}",
            user_id=user_id,
            name=name,
            base_url=base_url,
            api_key_ciphertext=self._secret_box.encrypt(api_key),
            api_key_last4=last_four(api_key),
            api_style=api_style,
            auth_header=self._optional_text(payload.auth_header),
            auth_prefix=payload.auth_prefix,
            default_model=None,
            models_json="[]",
            enabled=True,
            daily_call_limit=payload.daily_call_limit,
            currency=(payload.currency or DEFAULT_CURRENCY).strip() or DEFAULT_CURRENCY,
            input_price_per_million=payload.input_price_per_million,
            output_price_per_million=payload.output_price_per_million,
            created_at=now,
            updated_at=now,
        )
        with session_scope(self._registry) as session:
            session.add(connection)
            session.flush()
        return self.get_connection(connection.id, user_id)

    def update_connection(self, connection_id: str, user_id: str, payload) -> dict:
        data = payload.model_dump(exclude_unset=True)
        with session_scope(self._registry) as session:
            connection = self._owned(session, connection_id, user_id)
            if "name" in data and data["name"] is not None:
                name = data["name"].strip()
                if not name:
                    raise AiConnectionError("invalid_name", "请填写接入点名称")
                connection.name = name
            if "base_url" in data and data["base_url"] is not None:
                validated = self._validated_base_url(data["base_url"])
                if validated != connection.base_url:
                    connection.capabilities_json = "{}"
                connection.base_url = validated
            if data.get("api_key"):
                api_key = data["api_key"].strip()
                connection.api_key_ciphertext = self._secret_box.encrypt(api_key)
                connection.api_key_last4 = last_four(api_key)
                connection.capabilities_json = "{}"
            if "api_style" in data:
                style = self._normalized_style(data["api_style"])
                if style != (connection.api_style or "openai_chat"):
                    # A probe result belongs to the protocol it was measured
                    # with; switching protocols makes it stale.
                    connection.capabilities_json = "{}"
                connection.api_style = style
            if "auth_header" in data:
                connection.auth_header = self._optional_text(data["auth_header"])
            if "auth_prefix" in data:
                connection.auth_prefix = data["auth_prefix"]
            if "default_model" in data:
                model = (data["default_model"] or "").strip() or None
                known = {item.id for item in _parse_models(connection.models_json)}
                if model is not None and known and model not in known:
                    raise AiConnectionError(
                        "unknown_model", "默认模型不在已获取的模型列表中，请先刷新模型列表"
                    )
                connection.default_model = model
            if "daily_call_limit" in data and data["daily_call_limit"] is not None:
                connection.daily_call_limit = int(data["daily_call_limit"])
            if "currency" in data and data["currency"] is not None:
                connection.currency = data["currency"].strip() or DEFAULT_CURRENCY
            if "input_price_per_million" in data:
                connection.input_price_per_million = data["input_price_per_million"]
            if "output_price_per_million" in data:
                connection.output_price_per_million = data["output_price_per_million"]
            if "enabled" in data and data["enabled"] is not None:
                connection.enabled = bool(data["enabled"])
            session.flush()
            connection_id = connection.id
        return self.get_connection(connection_id, user_id)

    def delete_connection(self, connection_id: str, user_id: str) -> None:
        with session_scope(self._registry) as session:
            connection = self._owned(session, connection_id, user_id)
            session.delete(connection)

    def set_models(self, connection_id: str, user_id: str, models: list[AiModelEntry]) -> dict:
        unique: dict[str, AiModelEntry] = {}
        for item in models:
            unique[item.id] = _normalized_model(item)
        if len(unique) > 400:
            raise AiConnectionError("too_many_models", "模型数量超过 400 个上限")
        with session_scope(self._registry) as session:
            connection = self._owned(session, connection_id, user_id)
            connection.models_json = _dump_models(list(unique.values()))
            if connection.default_model and connection.default_model not in unique:
                connection.default_model = None
            session.flush()
        return self.get_connection(connection_id, user_id)

    # ------------------------------------------------------------ probing
    def _decrypt_key(self, connection: AiConnection) -> str:
        try:
            return self._secret_box.decrypt(connection.api_key_ciphertext)
        except SecretBoxError as exc:
            raise AiConnectionError("key_unreadable", str(exc)) from exc

    def probe_connection(self, connection_id: str, user_id: str) -> dict:
        with session_scope(self._registry) as session:
            connection = self._owned(session, connection_id, user_id)
            api_key = self._decrypt_key(connection)
            base_url = connection.base_url
            api_style = connection.api_style or "openai_chat"
            auth_header = connection.auth_header
            auth_prefix = connection.auth_prefix
        try:
            result = provider.probe(
                base_url,
                api_key,
                self._environ,
                style=api_style,
                auth_header=auth_header,
                auth_prefix=auth_prefix,
            )
        except provider.ProviderError as exc:
            self._record_test(connection_id, user_id, "failed", exc.message, None, [])
            raise AiConnectionError(exc.code, exc.message) from exc
        models = [AiModelEntry(id=item.id, vision=item.vision) for item in result.models]
        self._record_test(
            connection_id,
            user_id,
            "ok",
            result.message,
            result.latency_ms,
            models,
            base_url=result.base_url,
        )
        return {
            "ok": True,
            "base_url": result.base_url,
            "message": result.message,
            "latency_ms": result.latency_ms,
            "models": [item.model_dump() for item in models],
            "tested_at": datetime.now(timezone.utc),
        }

    def _record_test(
        self,
        connection_id: str,
        user_id: str,
        status: str,
        message: str,
        latency_ms: int | None,
        models: list[AiModelEntry],
        *,
        base_url: str | None = None,
    ) -> None:
        with session_scope(self._registry) as session:
            connection = self._owned(session, connection_id, user_id)
            connection.last_test_status = status
            connection.last_test_message = message[:1000]
            connection.last_test_at = datetime.now(timezone.utc)
            connection.last_test_latency_ms = latency_ms
            if status == "ok":
                if base_url:
                    connection.base_url = base_url
                if models:
                    connection.models_json = _dump_models(models)
                    if not connection.default_model:
                        preferred = next(
                            (item for item in models if item.vision), models[0]
                        )
                        connection.default_model = preferred.id
                elif not connection.models_json:
                    connection.models_json = "[]"

    def probe_capabilities(
        self,
        connection_id: str,
        user_id: str,
        model: str | None = None,
        checks: list[str] | None = None,
        level: str | None = None,
    ) -> dict:
        """Call the provider for real and store what each channel did.

        Every result here is measured with the user's own key and endpoint, and
        each call is written to the usage log, so the "text / vision works"
        badges on the page are never an inference from the model name.
        """
        wanted: list[str] = []
        for check in checks or ["text", "vision"]:
            if check not in ("text", "vision"):
                raise AiConnectionError("invalid_check", "只支持 text 和 vision 两项检测")
            if check not in wanted:
                wanted.append(check)
        if not wanted:
            wanted = ["text", "vision"]

        with session_scope(self._registry) as session:
            connection = self._owned(session, connection_id, user_id)
            api_key = self._decrypt_key(connection)
            base_url = connection.base_url
            api_style = connection.api_style or "openai_chat"
            auth_header = connection.auth_header
            auth_prefix = connection.auth_prefix
            chosen = (model or "").strip() or (connection.default_model or "")
            if not chosen:
                raise AiConnectionError("missing_model", "请先选择一个模型再实测")
            catalogue = _parse_models(connection.models_json)
            known = {item.id for item in catalogue}
            if known and chosen not in known:
                raise AiConnectionError(
                    "unknown_model", "该模型不在已获取的模型列表中，请先刷新模型列表"
                )
            _, selected_level, reasoning = self._resolve_reasoning(
                catalogue, chosen, level
            )
            name = connection.name
            currency = connection.currency or DEFAULT_CURRENCY
            price_in = connection.input_price_per_million
            price_out = connection.output_price_per_million

        try:
            probe = provider.probe_capabilities(
                base_url=base_url,
                api_key=api_key,
                model=chosen,
                style=api_style,
                checks=tuple(wanted),
                reasoning=reasoning,
                auth_header=auth_header,
                auth_prefix=auth_prefix,
                environ=self._environ,
            )
        except provider.ProviderError as exc:
            raise AiConnectionError(exc.code, exc.message) from exc

        now = datetime.now(timezone.utc)
        probed: dict[str, dict] = {}
        for key, result in probe.results.items():
            probed[key] = {
                "status": result.status,
                "message": result.message,
                "at": now.isoformat(),
                "latency_ms": result.latency_ms,
                "sample": result.sample,
                "model": chosen,
                "level": selected_level,
            }
            self.record_usage(
                user_id=user_id,
                connection_id=connection_id,
                connection_name=name,
                model=chosen,
                purpose="capability_probe",
                status="failed" if result.status == "failed" else "success",
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                latency_ms=result.latency_ms,
                error_code=result.error_code,
                currency=currency,
                input_price_per_million=price_in,
                output_price_per_million=price_out,
            )

        with session_scope(self._registry) as session:
            connection = self._owned(session, connection_id, user_id)
            merged = _parse_capabilities(connection.capabilities_json)
            merged.update(probed)
            connection.capabilities_json = json.dumps(merged, ensure_ascii=False)
            session.flush()

        return {
            "model": chosen,
            "level": selected_level,
            "results": probed,
            "connection": self.get_connection(connection_id, user_id),
        }

    @staticmethod
    def _resolve_reasoning(
        catalogue: list[AiModelEntry], chosen: str, level: str | None
    ) -> tuple[AiModelEntry | None, str | None, tuple[str, str] | None]:
        entry = next((item for item in catalogue if item.id == chosen), None)
        config = entry.reasoning if entry is not None else None
        selected = (level or "").strip() or None
        if selected is not None:
            if config is None or config.mode == "none":
                raise AiConnectionError(
                    "reasoning_unsupported",
                    "该模型还没有配置推理档位，请先到「模型」里设置",
                )
            if config.levels and selected not in config.levels:
                raise AiConnectionError("invalid_reasoning", "该档位不在模型支持的列表中")
        elif (
            config is not None
            and config.mode != "none"
            and config.default
        ):
            selected = config.default
        reasoning = (
            (config.mode, selected)
            if config is not None and config.mode != "none" and selected
            else None
        )
        return entry, selected, reasoning

    def prepare_call(
        self,
        connection_id: str,
        user_id: str,
        *,
        model: str | None = None,
        level: str | None = None,
        offset_minutes: int = 480,
    ) -> dict:
        """Resolve everything one business call needs, and enforce the daily cap.

        Returns the decrypted key for the caller to hand to ``provider``; the
        key never leaves the server process.
        """
        with session_scope(self._registry) as session:
            connection = self._owned(session, connection_id, user_id)
            if not connection.enabled:
                raise AiConnectionError("disabled", "该接入点已停用，请先在 AI 接入页启用")
            chosen = (model or "").strip() or (connection.default_model or "")
            if not chosen:
                raise AiConnectionError("missing_model", "请先选择一个模型")
            catalogue = _parse_models(connection.models_json)
            known = {item.id for item in catalogue}
            if known and chosen not in known:
                raise AiConnectionError(
                    "unknown_model", "该模型不在已获取的模型列表中，请先刷新模型列表"
                )
            _, selected_level, reasoning = self._resolve_reasoning(
                catalogue, chosen, level
            )
            runtime = {
                "connection_id": connection.id,
                "name": connection.name,
                "base_url": connection.base_url,
                "api_key": self._decrypt_key(connection),
                "style": connection.api_style or "openai_chat",
                "auth_header": connection.auth_header,
                "auth_prefix": connection.auth_prefix,
                "model": chosen,
                "level": selected_level,
                "reasoning": reasoning,
                "currency": connection.currency or DEFAULT_CURRENCY,
                "price_in": connection.input_price_per_million,
                "price_out": connection.output_price_per_million,
                "daily_call_limit": int(connection.daily_call_limit or 0),
            }
        limit = runtime["daily_call_limit"]
        if limit > 0:
            today = self._today_stats(user_id, offset_minutes).get(connection_id, {})
            used = int(today.get("calls", 0))
            if used >= limit:
                raise AiConnectionError(
                    "quota_exceeded",
                    f"今日已调用 {used} 次，达到该接入点每日上限 {limit} 次；明天再试或调高上限",
                )
        return runtime

    # ------------------------------------------------------------ usage
    def record_usage(
        self,
        *,
        user_id: str,
        connection_id: str,
        connection_name: str,
        model: str,
        purpose: str,
        status: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        latency_ms: int | None = None,
        frame_id: str | None = None,
        error_code: str | None = None,
        currency: str | None = None,
        input_price_per_million: float | None = None,
        output_price_per_million: float | None = None,
    ) -> str:
        total = max(0, prompt_tokens) + max(0, completion_tokens)
        cost = estimate_cost(
            input_price_per_million,
            output_price_per_million,
            prompt_tokens,
            completion_tokens,
        )
        now = datetime.now(timezone.utc)
        event = AiUsageEvent(
            id=f"aiu-{uuid.uuid4().hex}",
            user_id=user_id,
            connection_id=connection_id,
            connection_name=connection_name,
            model=model[:200],
            purpose=purpose[:32],
            status=status,
            error_code=error_code,
            prompt_tokens=max(0, prompt_tokens),
            completion_tokens=max(0, completion_tokens),
            total_tokens=total,
            estimated_cost=cost,
            currency=currency or DEFAULT_CURRENCY,
            latency_ms=latency_ms,
            frame_id=frame_id,
            created_at=now,
        )
        with session_scope(self._registry) as session:
            session.add(event)
            connection_row = session.get(AiConnection, connection_id)
            if connection_row is not None and connection_row.user_id == user_id:
                connection_row.last_used_at = now
        return event.id

    def usage_summary(self, user_id: str, days: int = 7, offset_minutes: int = 480) -> dict:
        days = max(1, min(90, days))
        offset_minutes = max(-720, min(840, offset_minutes))
        since = _local_day_start_utc(offset_minutes, days_ago=days - 1)
        until = datetime.now(timezone.utc)
        today = _local_date(until, offset_minutes)
        with session_scope(self._registry) as session:
            events = session.scalars(
                select(AiUsageEvent)
                .where(
                    AiUsageEvent.user_id == user_id,
                    AiUsageEvent.created_at >= since,
                    AiUsageEvent.created_at <= until,
                )
                .order_by(AiUsageEvent.created_at.asc())
                .limit(MAX_SUMMARY_EVENTS)
            ).all()
            names = {
                row.id: row.name
                for row in session.scalars(
                    select(AiConnection).where(AiConnection.user_id == user_id)
                ).all()
            }
            data = [
                {
                    "connection_id": event.connection_id,
                    "connection_name": event.connection_name or names.get(event.connection_id, ""),
                    "model": event.model,
                    "status": event.status,
                    "prompt_tokens": int(event.prompt_tokens or 0),
                    "completion_tokens": int(event.completion_tokens or 0),
                    "total_tokens": int(event.total_tokens or 0),
                    "estimated_cost": event.estimated_cost,
                    "currency": event.currency or DEFAULT_CURRENCY,
                    "created_at": as_utc(event.created_at),
                }
                for event in events
            ]

        def accumulate(items: list[dict]) -> AiUsageTotals:
            totals = _empty_totals()
            for item in items:
                totals.calls += 1
                if item["status"] == "success":
                    totals.success_calls += 1
                else:
                    totals.error_calls += 1
                totals.prompt_tokens += item["prompt_tokens"]
                totals.completion_tokens += item["completion_tokens"]
                totals.total_tokens += item["total_tokens"]
                _add_cost(totals.cost_by_currency, item["currency"], item["estimated_cost"])
            return totals

        totals = accumulate(data)
        today_items = [
            item for item in data if _local_date(item["created_at"], offset_minutes) == today
        ]
        today_totals = accumulate(today_items)

        by_connection: dict[str, dict] = {}
        by_model: dict[str, dict] = {}
        daily: dict[str, dict] = {}
        for item in data:
            conn = by_connection.setdefault(
                item["connection_id"],
                {
                    "key": item["connection_id"],
                    "label": item["connection_name"],
                    "calls": 0,
                    "total_tokens": 0,
                    "currency": item["currency"],
                    "estimated_cost": 0.0,
                    "cost_by_currency": {},
                },
            )
            conn["calls"] += 1
            conn["total_tokens"] += item["total_tokens"]
            if conn["currency"] != item["currency"]:
                conn["currency"] = None
                conn["estimated_cost"] = None
            if item["estimated_cost"] is not None and conn["estimated_cost"] is not None:
                conn["estimated_cost"] = round(
                    conn["estimated_cost"] + item["estimated_cost"], 8
                )
            _add_cost(conn["cost_by_currency"], item["currency"], item["estimated_cost"])

            model = by_model.setdefault(
                item["model"],
                {
                    "key": item["model"],
                    "label": item["model"],
                    "calls": 0,
                    "total_tokens": 0,
                    "cost_by_currency": {},
                },
            )
            model["calls"] += 1
            model["total_tokens"] += item["total_tokens"]
            _add_cost(model["cost_by_currency"], item["currency"], item["estimated_cost"])

            date_key = _local_date(item["created_at"], offset_minutes).isoformat()
            day = daily.setdefault(
                date_key,
                {"date": date_key, "calls": 0, "total_tokens": 0, "cost_by_currency": {}},
            )
            day["calls"] += 1
            day["total_tokens"] += item["total_tokens"]
            _add_cost(day["cost_by_currency"], item["currency"], item["estimated_cost"])

        for index in range(days):
            date_key = (today - timedelta(days=days - 1 - index)).isoformat()
            daily.setdefault(
                date_key,
                {"date": date_key, "calls": 0, "total_tokens": 0, "cost_by_currency": {}},
            )

        return {
            "days": days,
            "since": since,
            "until": until,
            "utc_offset_minutes": offset_minutes,
            "totals": totals.model_dump(),
            "today": today_totals.model_dump(),
            "by_connection": [
                AiUsageBucket(**item).model_dump()
                for item in sorted(
                    by_connection.values(), key=lambda entry: entry["calls"], reverse=True
                )
            ],
            "by_model": [
                AiUsageBucket(**item).model_dump()
                for item in sorted(
                    by_model.values(), key=lambda entry: entry["calls"], reverse=True
                )
            ],
            "daily": [
                AiUsageDaily(**item).model_dump()
                for item in sorted(daily.values(), key=lambda entry: entry["date"])
            ],
        }

    def list_events(self, user_id: str, limit: int = 50, offset: int = 0) -> dict:
        limit = max(1, min(200, limit))
        offset = max(0, offset)
        with session_scope(self._registry) as session:
            total = session.scalar(
                select(func.count(AiUsageEvent.id)).where(AiUsageEvent.user_id == user_id)
            )
            rows = session.scalars(
                select(AiUsageEvent)
                .where(AiUsageEvent.user_id == user_id)
                .order_by(AiUsageEvent.created_at.desc())
                .limit(limit)
                .offset(offset)
            ).all()
            items = [
                AiUsageEventResponse(
                    id=row.id,
                    connection_id=row.connection_id,
                    connection_name=row.connection_name,
                    model=row.model,
                    purpose=row.purpose,
                    status=row.status,
                    error_code=row.error_code,
                    prompt_tokens=row.prompt_tokens,
                    completion_tokens=row.completion_tokens,
                    total_tokens=row.total_tokens,
                    estimated_cost=row.estimated_cost,
                    currency=row.currency,
                    latency_ms=row.latency_ms,
                    created_at=as_utc(row.created_at),
                ).model_dump()
                for row in rows
            ]
        return {"items": items, "total": int(total or 0), "limit": limit, "offset": offset}


def secret_box_for(storage_root: Path, environ=os.environ) -> SecretBox:
    from yolo_factory.ai.crypto import load_or_create_key

    return SecretBox(load_or_create_key(storage_root / "registry" / "ai_secret.key", environ))
