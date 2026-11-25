from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class AiModelReasoning(BaseModel):
    """How this model exposes its reasoning depth.

    ``effort`` is the OpenAI family ("minimal"/"low"/"medium"/"high"), sent as
    ``reasoning_effort`` (chat) or ``reasoning.effort`` (responses).
    ``budget`` is a token budget, sent as ``thinking.budget_tokens`` for
    Anthropic Messages. ``levels`` is what the user configured for this model;
    an empty list means "not sure", and the UI then treats it as unsupported.
    """

    mode: str = "none"
    levels: list[str] = Field(default_factory=list)
    default: str | None = None


class AiModelEntry(BaseModel):
    id: str = Field(min_length=1, max_length=200)
    vision: bool = False
    reasoning: AiModelReasoning | None = None


class AiTestInfo(BaseModel):
    status: str
    message: str
    at: datetime | None = None
    latency_ms: int | None = None


class AiCapabilityInfo(BaseModel):
    """Result of one real call that exercised text or vision."""

    status: str = "unverified"
    message: str = ""
    at: datetime | None = None
    latency_ms: int | None = None
    sample: str | None = None
    model: str | None = None
    level: str | None = None


class AiConnectionResponse(BaseModel):
    id: str
    name: str
    base_url: str
    api_key_last4: str
    api_style: str = "openai_chat"
    auth_header: str | None = None
    auth_prefix: str | None = None
    default_model: str | None = None
    models: list[AiModelEntry] = Field(default_factory=list)
    capabilities: dict[str, AiCapabilityInfo] = Field(default_factory=dict)
    enabled: bool = True
    daily_call_limit: int = 0
    currency: str = "CNY"
    input_price_per_million: float | None = None
    output_price_per_million: float | None = None
    last_test: AiTestInfo | None = None
    last_used_at: datetime | None = None
    created_at: datetime
    updated_at: datetime
    today_calls: int = 0
    today_tokens: int = 0
    today_cost: float | None = None


class AiConnectionCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    base_url: str = Field(min_length=1, max_length=2048)
    api_key: str = Field(min_length=1, max_length=4096)
    api_style: str = Field(default="openai_chat", max_length=32)
    auth_header: str | None = Field(default=None, max_length=64)
    auth_prefix: str | None = Field(default=None, max_length=64)
    daily_call_limit: int = Field(default=0, ge=0, le=100_000)
    currency: str = Field(default="CNY", max_length=8)
    input_price_per_million: float | None = Field(default=None, ge=0, le=1_000_000)
    output_price_per_million: float | None = Field(default=None, ge=0, le=1_000_000)


class AiConnectionUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    base_url: str | None = Field(default=None, min_length=1, max_length=2048)
    # Empty string means "keep the saved key".
    api_key: str | None = Field(default=None, max_length=4096)
    api_style: str | None = Field(default=None, max_length=32)
    # Empty string resets the override back to the protocol default.
    auth_header: str | None = Field(default=None, max_length=64)
    auth_prefix: str | None = Field(default=None, max_length=64)
    default_model: str | None = Field(default=None, max_length=200)
    daily_call_limit: int | None = Field(default=None, ge=0, le=100_000)
    currency: str | None = Field(default=None, max_length=8)
    input_price_per_million: float | None = Field(default=None, ge=0, le=1_000_000)
    output_price_per_million: float | None = Field(default=None, ge=0, le=1_000_000)
    enabled: bool | None = None


class AiModelsUpdate(BaseModel):
    models: list[AiModelEntry] = Field(default_factory=list)


class AiConnectionTestResponse(BaseModel):
    ok: bool
    base_url: str
    message: str
    latency_ms: int | None = None
    models: list[AiModelEntry] = Field(default_factory=list)
    tested_at: datetime


class AiCapabilityProbeRequest(BaseModel):
    model: str | None = Field(default=None, max_length=200)
    checks: list[str] = Field(default_factory=lambda: ["text", "vision"])
    # Empty string means "model default"; a value must be one of the model's
    # configured reasoning levels.
    level: str | None = Field(default=None, max_length=32)


class AiCapabilityProbeResponse(BaseModel):
    model: str
    level: str | None = None
    results: dict[str, AiCapabilityInfo] = Field(default_factory=dict)
    connection: AiConnectionResponse


class AiFrameReviewRequest(BaseModel):
    # Omitted means "the first enabled connection that has a model".
    connection_id: str | None = Field(default=None, max_length=64)
    model: str | None = Field(default=None, max_length=200)
    level: str | None = Field(default=None, max_length=32)


class AiFrameReviewFinding(BaseModel):
    # missing | wrong_class | duplicate | loose_box
    kind: str
    # Null when the model described a problem it could not tie to a real box.
    shape_id: str | None = None
    ref: str | None = None
    expected_class: str | None = None
    message: str
    confidence: float | None = None


class AiFrameReviewResponse(BaseModel):
    id: str
    frame_id: str
    task_id: str
    connection_id: str
    connection_name: str
    model: str
    level: str | None = None
    verdict: str
    summary: str = ""
    findings: list[AiFrameReviewFinding] = Field(default_factory=list)
    # Findings the model produced that could not be tied to a real box.
    dropped: int = 0
    shape_count: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost: float | None = None
    currency: str = "CNY"
    latency_ms: int | None = None
    created_at: datetime


class AiUsageTotals(BaseModel):
    calls: int = 0
    success_calls: int = 0
    error_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    # Costs are only additive within one currency; the map keeps mixed
    # connections from being added together.
    cost_by_currency: dict[str, float] = Field(default_factory=dict)


class AiUsageBucket(BaseModel):
    key: str
    label: str
    calls: int = 0
    total_tokens: int = 0
    currency: str | None = None
    estimated_cost: float | None = None
    cost_by_currency: dict[str, float] = Field(default_factory=dict)


class AiUsageDaily(BaseModel):
    date: str
    calls: int = 0
    total_tokens: int = 0
    cost_by_currency: dict[str, float] = Field(default_factory=dict)


class AiUsageSummary(BaseModel):
    days: int
    since: datetime
    until: datetime
    utc_offset_minutes: int
    totals: AiUsageTotals
    today: AiUsageTotals
    by_connection: list[AiUsageBucket] = Field(default_factory=list)
    by_model: list[AiUsageBucket] = Field(default_factory=list)
    daily: list[AiUsageDaily] = Field(default_factory=list)


class AiUsageEventResponse(BaseModel):
    id: str
    connection_id: str
    connection_name: str
    model: str
    purpose: str
    status: str
    error_code: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost: float | None = None
    currency: str = "CNY"
    latency_ms: int | None = None
    created_at: datetime


class AiUsageEventPage(BaseModel):
    items: list[AiUsageEventResponse]
    total: int
    limit: int
    offset: int
