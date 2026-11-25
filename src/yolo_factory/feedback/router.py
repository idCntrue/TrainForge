from __future__ import annotations

from fastapi import APIRouter, FastAPI, Query, Request, Response
from fastapi import HTTPException

from yolo_factory.auth.models import ROLE_SUPER_ADMIN
from yolo_factory.auth.service import AuthError
from yolo_factory.feedback import service
from yolo_factory.feedback.schemas import (
    Actor,
    AppReleaseCreate,
    AppReleaseSummary,
    AppReleaseUpdate,
    FeedbackBoardResponse,
    FeedbackPostCreate,
    FeedbackPostDetailResponse,
    FeedbackPostResponse,
    FeedbackPostUpdate,
    FeedbackReplyCreate,
    FeedbackReplyResponse,
    FeedbackSeenRequest,
    FeedbackVoteResponse,
)
from yolo_factory.registry.database import Registry


def resolve_actor(app: FastAPI, request: Request) -> Actor:
    """The signed-in user, or the local stand-in when auth is disabled."""
    user = getattr(request.state, "auth_user", None)
    if user is not None:
        return Actor(
            id=user.id,
            username=user.username,
            display_name=user.display_name,
            is_super_admin=user.role == ROLE_SUPER_ADMIN,
        )
    if getattr(app.state, "auth_enabled", True):
        raise AuthError(401, "unauthenticated", "请先登录")
    # Auth is switched off for local/test use; the board still needs a stable
    # author identity, which create_app provisions as ``local-operator``.
    return service.local_actor()


def _http_error(exc: service.FeedbackError) -> HTTPException:
    return HTTPException(
        status_code=exc.status_code,
        detail={"code": exc.code, "message": exc.message},
    )


def register_feedback_routes(app: FastAPI) -> None:
    registry: Registry = app.state.registry
    router = APIRouter(prefix="/api")

    @router.get("/releases", response_model=list[AppReleaseSummary])
    def list_releases(request: Request) -> list[AppReleaseSummary]:
        return service.list_releases(registry, resolve_actor(app, request))

    @router.get("/releases/{release_id}/feedback", response_model=FeedbackBoardResponse)
    def board(
        request: Request,
        release_id: str,
        sort: str = Query(default="new", pattern="^(new|top)$"),
        category: str | None = Query(default=None),
        status: str | None = Query(default=None),
        limit: int = Query(default=20, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
    ) -> FeedbackBoardResponse:
        try:
            return service.board(
                registry,
                resolve_actor(app, request),
                release_id,
                sort=sort,
                category=category,
                status=status,
                limit=limit,
                offset=offset,
            )
        except service.FeedbackError as exc:
            raise _http_error(exc) from exc

    @router.post(
        "/releases/{release_id}/feedback",
        response_model=FeedbackPostResponse,
        status_code=201,
    )
    def create_post(
        request: Request, release_id: str, payload: FeedbackPostCreate
    ) -> FeedbackPostResponse:
        try:
            return service.create_post(
                registry,
                resolve_actor(app, request),
                release_id,
                category=payload.category,
                body=payload.body,
            )
        except service.FeedbackError as exc:
            raise _http_error(exc) from exc

    @router.post("/releases", response_model=AppReleaseSummary, status_code=201)
    def create_release(request: Request, payload: AppReleaseCreate) -> AppReleaseSummary:
        try:
            return service.create_release(
                registry,
                resolve_actor(app, request),
                version=payload.version,
                title=payload.title,
                notes=payload.notes,
            )
        except service.FeedbackError as exc:
            raise _http_error(exc) from exc

    @router.patch("/releases/{release_id}", response_model=AppReleaseSummary)
    def update_release(
        request: Request, release_id: str, payload: AppReleaseUpdate
    ) -> AppReleaseSummary:
        try:
            return service.update_release(
                registry,
                resolve_actor(app, request),
                release_id,
                title=payload.title,
                notes=payload.notes,
            )
        except service.FeedbackError as exc:
            raise _http_error(exc) from exc

    @router.get("/feedback/unread")
    def unread(request: Request) -> dict:
        total, by_release = service.unread_totals(registry, resolve_actor(app, request))
        return {"total": total, "by_release": by_release}

    @router.post("/feedback/seen", status_code=204)
    def seen(request: Request, payload: FeedbackSeenRequest) -> Response:
        try:
            service.mark_seen(registry, resolve_actor(app, request), payload.release_id)
        except service.FeedbackError as exc:
            raise _http_error(exc) from exc
        return Response(status_code=204)

    @router.get("/feedback/{post_id}", response_model=FeedbackPostDetailResponse)
    def detail(request: Request, post_id: str) -> FeedbackPostDetailResponse:
        try:
            return service.post_detail(registry, resolve_actor(app, request), post_id)
        except service.FeedbackError as exc:
            raise _http_error(exc) from exc

    @router.patch("/feedback/{post_id}", response_model=FeedbackPostResponse)
    def update_post(
        request: Request, post_id: str, payload: FeedbackPostUpdate
    ) -> FeedbackPostResponse:
        try:
            return service.update_post(
                registry,
                resolve_actor(app, request),
                post_id,
                body=payload.body,
                status=payload.status,
            )
        except service.FeedbackError as exc:
            raise _http_error(exc) from exc

    @router.delete("/feedback/{post_id}", status_code=204)
    def delete_post(request: Request, post_id: str) -> Response:
        try:
            service.delete_post(registry, resolve_actor(app, request), post_id)
        except service.FeedbackError as exc:
            raise _http_error(exc) from exc
        return Response(status_code=204)

    @router.post(
        "/feedback/{post_id}/replies", response_model=FeedbackReplyResponse, status_code=201
    )
    def add_reply(
        request: Request, post_id: str, payload: FeedbackReplyCreate
    ) -> FeedbackReplyResponse:
        try:
            return service.add_reply(
                registry, resolve_actor(app, request), post_id, body=payload.body
            )
        except service.FeedbackError as exc:
            raise _http_error(exc) from exc

    @router.delete("/feedback/replies/{reply_id}", status_code=204)
    def delete_reply(request: Request, reply_id: str) -> Response:
        try:
            service.delete_reply(registry, resolve_actor(app, request), reply_id)
        except service.FeedbackError as exc:
            raise _http_error(exc) from exc
        return Response(status_code=204)

    @router.post("/feedback/{post_id}/vote", response_model=FeedbackVoteResponse)
    def vote(request: Request, post_id: str) -> FeedbackVoteResponse:
        try:
            count, liked = service.vote(registry, resolve_actor(app, request), post_id, liked=True)
        except service.FeedbackError as exc:
            raise _http_error(exc) from exc
        return FeedbackVoteResponse(post_id=post_id, like_count=count, liked=liked)

    @router.delete("/feedback/{post_id}/vote", response_model=FeedbackVoteResponse)
    def unvote(request: Request, post_id: str) -> FeedbackVoteResponse:
        try:
            count, liked = service.vote(registry, resolve_actor(app, request), post_id, liked=False)
        except service.FeedbackError as exc:
            raise _http_error(exc) from exc
        return FeedbackVoteResponse(post_id=post_id, like_count=count, liked=liked)

    app.include_router(router)
