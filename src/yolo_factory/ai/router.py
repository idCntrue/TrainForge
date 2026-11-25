from __future__ import annotations

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request, Response

from yolo_factory.ai.review import AiReviewService, ReviewError
from yolo_factory.ai.schemas import (
    AiCapabilityProbeRequest,
    AiCapabilityProbeResponse,
    AiConnectionCreate,
    AiConnectionResponse,
    AiConnectionTestResponse,
    AiConnectionUpdate,
    AiFrameReviewRequest,
    AiFrameReviewResponse,
    AiModelsUpdate,
    AiUsageEventPage,
    AiUsageSummary,
)
from yolo_factory.ai.service import AiConnectionError, AiConnectionService


def _actor(request: Request) -> tuple[str, str]:
    user = getattr(request.state, "auth_user", None)
    if user is not None:
        return user.id, user.display_name
    if getattr(request.app.state, "auth_enabled", True):
        raise HTTPException(
            status_code=401,
            detail={"code": "unauthenticated", "message": "请先登录"},
        )
    # Local use with authentication switched off: the stand-in account is
    # created by the application factory.
    from yolo_factory.feedback.service import LOCAL_ACTOR_ID, LOCAL_ACTOR_NAME

    return LOCAL_ACTOR_ID, LOCAL_ACTOR_NAME


def _http_error(exc: AiConnectionError) -> HTTPException:
    status_code = 404 if exc.code == "not_found" else 422
    return HTTPException(
        status_code=status_code,
        detail={"code": exc.code, "message": exc.message},
    )


def register_ai_routes(app: FastAPI) -> None:
    service: AiConnectionService = app.state.ai_connections
    router = APIRouter(prefix="/api/ai")

    @router.get("/connections", response_model=list[AiConnectionResponse])
    def list_connections(
        request: Request,
        utc_offset_minutes: int = Query(default=480, ge=-720, le=840),
    ) -> list[dict]:
        user_id, _ = _actor(request)
        return service.list_connections(user_id, utc_offset_minutes)

    @router.post(
        "/connections", response_model=AiConnectionResponse, status_code=201
    )
    def create_connection(request: Request, payload: AiConnectionCreate) -> dict:
        user_id, _ = _actor(request)
        try:
            return service.create_connection(user_id, payload)
        except AiConnectionError as exc:
            raise _http_error(exc) from exc

    @router.get("/connections/{connection_id}", response_model=AiConnectionResponse)
    def get_connection(
        request: Request,
        connection_id: str,
        utc_offset_minutes: int = Query(default=480, ge=-720, le=840),
    ) -> dict:
        user_id, _ = _actor(request)
        try:
            return service.get_connection(connection_id, user_id, utc_offset_minutes)
        except AiConnectionError as exc:
            raise _http_error(exc) from exc

    @router.patch("/connections/{connection_id}", response_model=AiConnectionResponse)
    def update_connection(
        request: Request, connection_id: str, payload: AiConnectionUpdate
    ) -> dict:
        user_id, _ = _actor(request)
        try:
            return service.update_connection(connection_id, user_id, payload)
        except AiConnectionError as exc:
            raise _http_error(exc) from exc

    @router.delete("/connections/{connection_id}", status_code=204)
    def delete_connection(request: Request, connection_id: str) -> Response:
        user_id, _ = _actor(request)
        try:
            service.delete_connection(connection_id, user_id)
        except AiConnectionError as exc:
            raise _http_error(exc) from exc
        return Response(status_code=204)

    @router.post(
        "/connections/{connection_id}/test",
        response_model=AiConnectionTestResponse,
    )
    def test_connection(request: Request, connection_id: str) -> dict:
        user_id, _ = _actor(request)
        try:
            return service.probe_connection(connection_id, user_id)
        except AiConnectionError as exc:
            raise _http_error(exc) from exc

    @router.post(
        "/connections/{connection_id}/probe",
        response_model=AiCapabilityProbeResponse,
    )
    def probe_capabilities(
        request: Request, connection_id: str, payload: AiCapabilityProbeRequest
    ) -> dict:
        """Send one text and one image request and store the measured result."""
        user_id, _ = _actor(request)
        try:
            return service.probe_capabilities(
                connection_id, user_id, payload.model, payload.checks, payload.level
            )
        except AiConnectionError as exc:
            raise _http_error(exc) from exc

    @router.post(
        "/connections/{connection_id}/models/refresh",
        response_model=AiConnectionTestResponse,
    )
    def refresh_models(request: Request, connection_id: str) -> dict:
        """Same probe as /test; kept separate so the UI can name the action."""
        user_id, _ = _actor(request)
        try:
            return service.probe_connection(connection_id, user_id)
        except AiConnectionError as exc:
            raise _http_error(exc) from exc

    @router.put(
        "/connections/{connection_id}/models", response_model=AiConnectionResponse
    )
    def set_models(
        request: Request, connection_id: str, payload: AiModelsUpdate
    ) -> dict:
        user_id, _ = _actor(request)
        try:
            return service.set_models(connection_id, user_id, payload.models)
        except AiConnectionError as exc:
            raise _http_error(exc) from exc

    @router.get("/usage/summary", response_model=AiUsageSummary)
    def usage_summary(
        request: Request,
        days: int = Query(default=7, ge=1, le=90),
        utc_offset_minutes: int = Query(default=480, ge=-720, le=840),
    ) -> dict:
        user_id, _ = _actor(request)
        return service.usage_summary(user_id, days, utc_offset_minutes)

    @router.get("/usage/events", response_model=AiUsageEventPage)
    def usage_events(
        request: Request,
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> dict:
        user_id, _ = _actor(request)
        return service.list_events(user_id, limit, offset)

    app.include_router(router)


_REVIEW_ERROR_STATUS = {
    "not_found": 404,
    "image_missing": 404,
    "quota_exceeded": 429,
    "timeout": 504,
    "network_error": 502,
    "rate_limited": 503,
    "disabled": 422,
    "missing_model": 422,
    "unknown_model": 422,
    "missing_connection": 422,
    "image_unreadable": 422,
    "invalid_output": 422,
    "reasoning_unsupported": 422,
    "invalid_reasoning": 422,
}


def _review_http_error(exc: ReviewError) -> HTTPException:
    status_code = _REVIEW_ERROR_STATUS.get(exc.code, 502)
    detail: dict = {"code": exc.code, "message": exc.message}
    if exc.detail:
        detail["sample"] = exc.detail
    return HTTPException(status_code=status_code, detail=detail)


def register_ai_review_routes(app: FastAPI) -> None:
    """AI review of one annotation frame: advice only, never automatic edits."""

    def service_for(request: Request) -> AiReviewService:
        service = getattr(request.app.state, "ai_reviews", None)
        if service is None:
            raise HTTPException(
                status_code=503,
                detail={"code": "unavailable", "message": "AI 复核服务尚未就绪"},
            )
        return service

    @app.post(
        "/api/annotation-images/{frame_id}/ai-review",
        response_model=AiFrameReviewResponse,
    )
    def review_frame(
        request: Request,
        frame_id: str,
        payload: AiFrameReviewRequest,
        utc_offset_minutes: int = Query(default=480, ge=-720, le=840),
    ) -> dict:
        user_id, _ = _actor(request)
        try:
            return service_for(request).review(
                frame_id,
                user_id,
                connection_id=payload.connection_id,
                model=payload.model,
                level=payload.level,
                offset_minutes=utc_offset_minutes,
            )
        except ReviewError as exc:
            raise _review_http_error(exc) from exc

    @app.get(
        "/api/annotation-images/{frame_id}/ai-review",
        response_model=AiFrameReviewResponse | None,
    )
    def latest_frame_review(request: Request, frame_id: str) -> dict | None:
        user_id, _ = _actor(request)
        return service_for(request).latest(frame_id, user_id)
