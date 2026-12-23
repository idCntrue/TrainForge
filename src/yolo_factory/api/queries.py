from datetime import datetime, timezone
from pathlib import Path
import yaml

from sqlalchemy import case, func, or_, select

from yolo_factory.api.schemas import (
    DashboardSummary,
    DatasetReleaseSummary,
    FrameBatchBrief,
    TaskOverview,
    TaskReleaseBrief,
    TaskSummary,
    TaskUsage,
    VideoCollectionAssetSummary,
    VideoCollectionContents,
    VideoCollectionOverview,
    VideoCollectionSummary,
)
from yolo_factory.api.task_metadata import decode_task_classes
from yolo_factory.registry.database import Registry, session_scope
from yolo_factory.registry.models import (
    AnnotationExport,
    AnnotationImageRecord,
    AnnotationShapeRecord,
    DatasetRelease,
    FrameAsset,
    FrameBatch,
    InferenceRunRecord,
    ModelVersionRecord,
    Task,
    TrainingRunRecord,
    VideoAsset,
    VideoCollection,
)

_ACTIVE_TRAINING_STATUSES = ("queued", "running", "evaluating", "exporting", "verifying")


def _max_datetime(values: list[datetime | None]) -> datetime | None:
    """Latest timestamp, tolerating SQLite's mix of naive and aware datetimes."""
    present = [value for value in values if value is not None]
    if not present:
        return None
    if any(value.tzinfo is not None for value in present):
        present = [
            value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
            for value in present
        ]
    return max(present)


def dashboard_summary(registry: Registry) -> DashboardSummary:
    models = (
        Task,
        VideoCollection,
        VideoAsset,
        FrameBatch,
        AnnotationExport,
        DatasetRelease,
    )
    with session_scope(registry) as session:
        counts = [session.scalar(select(func.count()).select_from(model)) for model in models]
    return DashboardSummary(
        tasks=counts[0] or 0,
        video_collections=counts[1] or 0,
        video_assets=counts[2] or 0,
        frame_batches=counts[3] or 0,
        annotation_exports=counts[4] or 0,
        dataset_releases=counts[5] or 0,
    )


def list_tasks(registry: Registry) -> list[TaskSummary]:
    with session_scope(registry) as session:
        tasks = list(session.scalars(select(Task).order_by(Task.id)))
    result = []
    for task in tasks:
        classes, display_names = decode_task_classes(task.classes_json)
        result.append(TaskSummary(
            id=task.id,
            display_name=task.display_name,
            task_type=task.task_type,
            annotation_format=task.annotation_format,
            classes=classes,
            class_display_names=display_names,
            created_at=task.created_at,
        ))
    return result


def task_overviews(registry: Registry) -> list[TaskOverview]:
    """Task contracts plus their downstream footprint, in one round trip.

    Training runs, model versions and inference runs have no task column of
    their own: they inherit the task through their dataset release. Inference
    runs uploaded from an imported model therefore cannot be attributed to a
    task and are left out on purpose.
    """
    with session_scope(registry) as session:
        tasks = list(session.scalars(select(Task).order_by(Task.id)))

        annotation_rows = session.execute(
            select(AnnotationImageRecord.task_id, AnnotationImageRecord.status, func.count())
            .join(FrameAsset, FrameAsset.id == AnnotationImageRecord.frame_id)
            .where(FrameAsset.lifecycle_status == "active")
            .group_by(AnnotationImageRecord.task_id, AnnotationImageRecord.status)
        ).all()
        annotation_latest = dict(session.execute(
            select(AnnotationImageRecord.task_id, func.max(AnnotationImageRecord.updated_at))
            .join(FrameAsset, FrameAsset.id == AnnotationImageRecord.frame_id)
            .where(FrameAsset.lifecycle_status == "active")
            .group_by(AnnotationImageRecord.task_id)
        ).all())
        class_rows = session.execute(
            select(AnnotationImageRecord.task_id, AnnotationShapeRecord.class_name, func.count())
            .join(AnnotationShapeRecord, AnnotationShapeRecord.frame_id == AnnotationImageRecord.frame_id)
            .join(FrameAsset, FrameAsset.id == AnnotationImageRecord.frame_id)
            .where(
                FrameAsset.lifecycle_status == "active",
                AnnotationShapeRecord.status != "rejected",
            )
            .group_by(AnnotationImageRecord.task_id, AnnotationShapeRecord.class_name)
        ).all()

        collection_rows = session.execute(
            select(
                VideoCollection.task_id,
                func.count(func.distinct(VideoCollection.id)),
                func.count(VideoAsset.id),
                func.coalesce(func.sum(VideoAsset.size_bytes), 0),
            )
            .outerjoin(VideoAsset, VideoAsset.collection_id == VideoCollection.id)
            .group_by(VideoCollection.task_id)
        ).all()

        release_rows = session.execute(
            select(
                DatasetRelease.task_id,
                func.count(DatasetRelease.id),
                func.max(DatasetRelease.created_at),
            )
            .group_by(DatasetRelease.task_id)
        ).all()
        recent_release_rows = session.execute(
            select(
                DatasetRelease.task_id,
                DatasetRelease.id,
                DatasetRelease.version,
                DatasetRelease.display_name,
                DatasetRelease.status,
                DatasetRelease.created_at,
            ).order_by(DatasetRelease.created_at.desc())
        ).all()

        training_rows = session.execute(
            select(
                DatasetRelease.task_id,
                func.count(TrainingRunRecord.id),
                func.coalesce(
                    func.sum(case((TrainingRunRecord.status.in_(_ACTIVE_TRAINING_STATUSES), 1), else_=0)),
                    0,
                ),
                func.max(TrainingRunRecord.created_at),
            )
            .join(TrainingRunRecord, TrainingRunRecord.dataset_release_id == DatasetRelease.id)
            .group_by(DatasetRelease.task_id)
        ).all()

        model_rows = session.execute(
            select(
                DatasetRelease.task_id,
                func.count(ModelVersionRecord.id),
                func.coalesce(
                    func.sum(case((ModelVersionRecord.status == "published", 1), else_=0)),
                    0,
                ),
                func.max(ModelVersionRecord.created_at),
            )
            .join(ModelVersionRecord, ModelVersionRecord.dataset_release_id == DatasetRelease.id)
            .group_by(DatasetRelease.task_id)
        ).all()

        inference_rows = session.execute(
            select(
                DatasetRelease.task_id,
                func.count(InferenceRunRecord.id),
                func.max(InferenceRunRecord.created_at),
            )
            .join(ModelVersionRecord, ModelVersionRecord.id == InferenceRunRecord.model_version_id)
            .join(DatasetRelease, DatasetRelease.id == ModelVersionRecord.dataset_release_id)
            .group_by(DatasetRelease.task_id)
        ).all()

    annotation_counts: dict[str, dict[str, int]] = {}
    for task_id, status, count in annotation_rows:
        annotation_counts.setdefault(task_id, {})[status] = int(count)
    shape_counts: dict[str, dict[str, int]] = {}
    for task_id, class_name, count in class_rows:
        shape_counts.setdefault(task_id, {})[class_name] = int(count)
    collections = {
        task_id: (int(collection_count), int(asset_count), int(size))
        for task_id, collection_count, asset_count, size in collection_rows
    }
    releases = {
        task_id: (int(count), latest)
        for task_id, count, latest in release_rows
    }
    recent_releases: dict[str, list[TaskReleaseBrief]] = {}
    for task_id, release_id, version, display_name, status, created_at in recent_release_rows:
        bucket = recent_releases.setdefault(task_id, [])
        if len(bucket) < 3:
            bucket.append(TaskReleaseBrief(
                id=release_id,
                version=version,
                display_name=display_name,
                status=status,
                created_at=created_at,
            ))
    training = {
        task_id: (int(count), int(active), latest)
        for task_id, count, active, latest in training_rows
    }
    models = {
        task_id: (int(count), int(published), latest)
        for task_id, count, published, latest in model_rows
    }
    inference = {
        task_id: (int(count), latest)
        for task_id, count, latest in inference_rows
    }

    result: list[TaskOverview] = []
    for task in tasks:
        classes, display_names = decode_task_classes(task.classes_json)
        statuses = annotation_counts.get(task.id, {})
        totals = collections.get(task.id, (0, 0, 0))
        release_total, latest_release = releases.get(task.id, (0, None))
        training_total, training_active, latest_training = training.get(task.id, (0, 0, None))
        model_total, model_published, latest_model = models.get(task.id, (0, 0, None))
        inference_total, latest_inference = inference.get(task.id, (0, None))
        result.append(TaskOverview(
            id=task.id,
            display_name=task.display_name,
            task_type=task.task_type,
            annotation_format=task.annotation_format,
            classes=classes,
            class_display_names=display_names,
            created_at=task.created_at,
            usage=TaskUsage(
                image_total=sum(statuses.values()),
                image_pending=statuses.get("pending", 0),
                image_annotated=statuses.get("annotated", 0),
                image_reviewed=statuses.get("reviewed", 0),
                class_shape_counts=shape_counts.get(task.id, {}),
                collections=totals[0],
                video_assets=totals[1],
                video_bytes=totals[2],
                dataset_releases=release_total,
                latest_release_at=latest_release,
                recent_releases=recent_releases.get(task.id, []),
                training_runs=training_total,
                active_training_runs=training_active,
                latest_training_at=latest_training,
                models=model_total,
                published_models=model_published,
                latest_model_at=latest_model,
                inference_runs=inference_total,
                latest_inference_at=latest_inference,
                last_activity_at=_max_datetime([
                    task.created_at,
                    annotation_latest.get(task.id),
                    latest_release,
                    latest_training,
                    latest_model,
                    latest_inference,
                ]),
            ),
        ))
    return result


def count_video_collections(registry: Registry) -> int:
    with session_scope(registry) as session:
        return int(session.scalar(select(func.count()).select_from(VideoCollection)) or 0)


def list_video_collections(
    registry: Registry,
    *,
    limit: int | None = None,
    offset: int = 0,
) -> list[VideoCollectionSummary]:
    with session_scope(registry) as session:
        statement = (
            select(
                VideoCollection,
                func.count(VideoAsset.id),
                func.coalesce(func.sum(VideoAsset.size_bytes), 0),
            )
            .outerjoin(VideoAsset, VideoAsset.collection_id == VideoCollection.id)
            .group_by(VideoCollection.id)
            .order_by(VideoCollection.created_at.desc())
            .offset(offset)
        )
        if limit is not None:
            statement = statement.limit(limit)
        rows = list(session.execute(statement))
    return [
        VideoCollectionSummary(
            id=collection.id,
            task_id=collection.task_id,
            asset_count=asset_count,
            total_size_bytes=total_size,
            created_at=collection.created_at,
        )
        for collection, asset_count, total_size in rows
    ]


_VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv", ".m4v")
_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def _suffix_match(column, suffixes: tuple[str, ...]):
    lowered = func.lower(column)
    return or_(*[lowered.like(f"%{suffix}") for suffix in suffixes])


def _asset_kind(original_name: str) -> str:
    lowered = original_name.lower()
    return "video" if lowered.endswith(_VIDEO_SUFFIXES) else "image"


def _collection_overviews(
    registry: Registry,
    collection_id: str | None = None,
    collection_ids: list[str] | None = None,
) -> list[VideoCollectionOverview]:
    """每批素材 + 它已经产出的抽帧批次、帧状态和标注进度。

    分组聚合查询，与批次数量线性相关，不在浏览器里逐批拉帧。
    ``collection_id`` 只用于详情接口，避免把整张表都算一遍。
    """
    with session_scope(registry) as session:
        statement = select(VideoCollection).order_by(VideoCollection.created_at.desc())
        if collection_id is not None:
            statement = statement.where(VideoCollection.id == collection_id)
        if collection_ids is not None:
            statement = statement.where(VideoCollection.id.in_(collection_ids))
        collections = list(session.execute(statement).scalars())
        if not collections:
            return []
        collection_ids = [collection.id for collection in collections]

        asset_rows = list(
            session.execute(
                select(
                    VideoAsset.collection_id,
                    func.count(VideoAsset.id),
                    func.coalesce(func.sum(VideoAsset.size_bytes), 0),
                    func.coalesce(
                        func.sum(case((_suffix_match(VideoAsset.original_name, _VIDEO_SUFFIXES), 1), else_=0)),
                        0,
                    ),
                    func.coalesce(
                        func.sum(case((_suffix_match(VideoAsset.original_name, _IMAGE_SUFFIXES), 1), else_=0)),
                        0,
                    ),
                )
                .where(VideoAsset.collection_id.in_(collection_ids))
                .group_by(VideoAsset.collection_id)
            )
        )
        batch_rows = list(
            session.execute(
                select(FrameBatch)
                .where(FrameBatch.collection_id.in_(collection_ids))
                .order_by(FrameBatch.created_at.asc())
            ).scalars()
        )
        frame_rows = list(
            session.execute(
                select(FrameBatch.collection_id, FrameAsset.status, func.count(FrameAsset.id))
                .join(FrameAsset, FrameAsset.batch_id == FrameBatch.id)
                .where(
                    FrameAsset.lifecycle_status == "active",
                    FrameBatch.collection_id.in_(collection_ids),
                )
                .group_by(FrameBatch.collection_id, FrameAsset.status)
            )
        )
        annotation_rows = list(
            session.execute(
                select(
                    FrameBatch.collection_id,
                    AnnotationImageRecord.status,
                    func.count(AnnotationImageRecord.frame_id),
                )
                .join(FrameAsset, FrameAsset.batch_id == FrameBatch.id)
                .join(AnnotationImageRecord, AnnotationImageRecord.frame_id == FrameAsset.id)
                .where(
                    FrameAsset.lifecycle_status == "active",
                    FrameBatch.collection_id.in_(collection_ids),
                )
                .group_by(FrameBatch.collection_id, AnnotationImageRecord.status)
            )
        )
        # One representative image per batch: a kept frame if there is one,
        # otherwise whatever survived screening.
        ranked_frames = (
            select(
                FrameBatch.collection_id.label("collection_id"),
                FrameAsset.id.label("frame_id"),
                func.row_number().over(
                    partition_by=FrameBatch.collection_id,
                    order_by=(
                        case((FrameAsset.status == "selected", 0), (FrameAsset.status == "candidate", 1), else_=2),
                        FrameAsset.frame_index,
                        FrameAsset.id,
                    ),
                ).label("rank"),
            )
            .join(FrameBatch, FrameAsset.batch_id == FrameBatch.id)
            .where(
                FrameAsset.lifecycle_status == "active",
                FrameBatch.collection_id.in_(collection_ids),
            )
            .subquery()
        )
        preview_rows = list(
            session.execute(
                select(ranked_frames.c.collection_id, ranked_frames.c.frame_id)
                .where(ranked_frames.c.rank == 1)
            )
        )
        ranked_assets = (
            select(
                VideoAsset.collection_id.label("collection_id"),
                VideoAsset.original_name.label("original_name"),
                func.row_number().over(
                    partition_by=VideoAsset.collection_id,
                    order_by=(VideoAsset.original_name, VideoAsset.id),
                ).label("rank"),
            )
            .where(VideoAsset.collection_id.in_(collection_ids))
            .subquery()
        )
        name_rows = list(
            session.execute(
                select(ranked_assets.c.collection_id, ranked_assets.c.original_name)
                .where(ranked_assets.c.rank <= 3)
            )
        )

    assets = {
        collection_id: (count, size, video_count, image_count)
        for collection_id, count, size, video_count, image_count in asset_rows
    }
    batches: dict[str, list[FrameBatch]] = {}
    for batch in batch_rows:
        batches.setdefault(batch.collection_id, []).append(batch)
    frames: dict[str, dict[str, int]] = {}
    for collection_id, status, count in frame_rows:
        frames.setdefault(collection_id, {})[status] = int(count)
    annotations: dict[str, dict[str, int]] = {}
    for collection_id, status, count in annotation_rows:
        annotations.setdefault(collection_id, {})[status] = int(count)
    previews = {collection_id: frame_id for collection_id, frame_id in preview_rows}
    names: dict[str, list[str]] = {}
    for collection_id, original_name in name_rows:
        names.setdefault(collection_id, []).append(original_name)

    result: list[VideoCollectionOverview] = []
    for collection in collections:
        count, size, video_count, image_count = assets.get(collection.id, (0, 0, 0, 0))
        collection_batches = batches.get(collection.id, [])
        statuses = frames.get(collection.id, {})
        annotation_counts = annotations.get(collection.id, {})
        latest = collection_batches[-1] if collection_batches else None
        result.append(
            VideoCollectionOverview(
                id=collection.id,
                task_id=collection.task_id,
                asset_count=int(count),
                total_size_bytes=int(size),
                created_at=collection.created_at,
                video_count=int(video_count),
                image_count=int(image_count),
                frame_batches=len(collection_batches),
                latest_batch_id=latest.id if latest else None,
                latest_batch_at=latest.created_at if latest else None,
                frame_total=sum(statuses.values()),
                frame_selected=statuses.get("selected", 0),
                frame_rejected=statuses.get("rejected", 0),
                frame_candidate=statuses.get("candidate", 0),
                preview_frame_id=previews.get(collection.id),
                asset_names=names.get(collection.id, []),
                annotation_total=sum(annotation_counts.values()),
                annotation_pending=annotation_counts.get("pending", 0),
                annotation_annotated=annotation_counts.get("annotated", 0),
                annotation_reviewed=annotation_counts.get("reviewed", 0),
            )
        )
    return result


_STAGE_NAMES = ("empty", "need-extract", "need-screen", "ready", "annotating", "done", "all-rejected")


def video_collection_overviews_page(registry: Registry, page: int = 1, page_size: int = 12,
                                    q: str | None = None, task_id: str | None = None,
                                    stage: str | None = None, sort: str = "recent_activity") -> dict:
    # These grouped summaries contain only the values needed to filter, count and
    # order collections. Detailed payloads and previews are fetched after LIMIT.
    assets = (select(VideoAsset.collection_id.label("cid"), func.count().label("n"),
                     func.max(VideoAsset.created_at).label("latest"))
              .group_by(VideoAsset.collection_id).subquery())
    batches = (select(FrameBatch.collection_id.label("cid"), func.count().label("n"),
                      func.max(FrameBatch.created_at).label("latest"))
               .group_by(FrameBatch.collection_id).subquery())
    frames = (select(FrameBatch.collection_id.label("cid"), func.count().label("n"),
                     func.sum(case((FrameAsset.status == "candidate", 1), else_=0)).label("candidate"),
                     func.sum(case((FrameAsset.status == "selected", 1), else_=0)).label("selected"),
                     func.sum(case((AnnotationImageRecord.status == "annotated", 1), else_=0)).label("annotated"),
                     func.sum(case((AnnotationImageRecord.status == "reviewed", 1), else_=0)).label("reviewed"),
                     func.max(AnnotationImageRecord.created_at).label("latest_annotation"))
              .select_from(FrameBatch).join(FrameAsset, FrameAsset.batch_id == FrameBatch.id)
              .outerjoin(AnnotationImageRecord, AnnotationImageRecord.frame_id == FrameAsset.id)
              .where(FrameAsset.lifecycle_status == "active")
              .group_by(FrameBatch.collection_id).subquery())
    n = lambda col: func.coalesce(col, 0)
    stage_expr = case(
        (n(assets.c.n) == 0, "empty"),
        (or_(n(batches.c.n) == 0, n(frames.c.n) == 0), "need-extract"),
        (n(frames.c.candidate) > 0, "need-screen"),
        (n(frames.c.selected) == 0, "all-rejected"),
        (n(frames.c.reviewed) >= n(frames.c.selected), "done"),
        (n(frames.c.annotated) + n(frames.c.reviewed) > 0, "annotating"),
        else_="ready")
    base = (select(VideoCollection.id.label("id"), VideoCollection.created_at.label("created_at"),
                   stage_expr.label("stage"),
                   func.max(VideoCollection.created_at, func.coalesce(assets.c.latest, VideoCollection.created_at),
                            func.coalesce(batches.c.latest, VideoCollection.created_at),
                            func.coalesce(frames.c.latest_annotation, VideoCollection.created_at)).label("activity"),
                   VideoCollection.task_id.label("task_id"))
            .outerjoin(assets, assets.c.cid == VideoCollection.id)
            .outerjoin(batches, batches.c.cid == VideoCollection.id)
            .outerjoin(frames, frames.c.cid == VideoCollection.id)).subquery()
    with session_scope(registry) as session:
        counts = dict(session.execute(select(base.c.stage, func.count()).group_by(base.c.stage)).all())
        statement = select(base.c.id).where(True)
        if task_id:
            statement = statement.where(base.c.task_id == task_id)
        if q and q.strip():
            pattern = "%" + q.strip().lower().replace("/", "//").replace("%", "/%").replace("_", "/_") + "%"
            task_match = select(Task.id).where(func.lower(Task.display_name).like(pattern, escape="/"))
            asset_match = select(VideoAsset.collection_id).where(func.lower(VideoAsset.original_name).like(pattern, escape="/"))
            statement = statement.where(or_(func.lower(base.c.id).like(pattern, escape="/"), func.lower(base.c.task_id).like(pattern, escape="/"),
                                            base.c.task_id.in_(task_match), base.c.id.in_(asset_match)))
        if stage:
            statement = statement.where(base.c.stage == stage)
        total = session.scalar(select(func.count()).select_from(statement.subquery())) or 0
        order = base.c.created_at if sort == "recent_created" else base.c.activity
        ids = list(session.scalars(statement.order_by(order.desc(), base.c.id.desc()).offset((page - 1) * page_size).limit(page_size)))
    rows = _collection_overviews(registry, collection_ids=ids) if ids else []
    by_id = {row.id: row for row in rows}
    return {"items": [by_id[i] for i in ids if i in by_id], "total": total, "page": page,
            "page_size": page_size, "stage_counts": {name: counts.get(name, 0) for name in _STAGE_NAMES}}


def video_collection_overviews(registry: Registry) -> list[VideoCollectionOverview]:
    return _collection_overviews(registry)


def video_collection_contents(
    registry: Registry,
    collection_id: str,
    *,
    asset_page: int = 1,
    asset_page_size: int = 24,
) -> VideoCollectionContents | None:
    """素材批次详情：文件清单、抽帧批次、缩略图，一次取回。"""
    overviews = _collection_overviews(registry, collection_id)
    if not overviews:
        return None
    overview = overviews[0]

    with session_scope(registry) as session:
        asset_total = int(
            session.scalar(
                select(func.count()).select_from(VideoAsset).where(VideoAsset.collection_id == collection_id)
            )
            or 0
        )
        assets = list(
            session.scalars(
                select(VideoAsset)
                .where(VideoAsset.collection_id == collection_id)
                .order_by(VideoAsset.original_name, VideoAsset.id)
                .offset(max(0, asset_page - 1) * asset_page_size)
                .limit(asset_page_size)
            )
        )
        asset_ids = [asset.id for asset in assets]
        posters: dict[str, str] = {}
        if asset_ids:
            ranked_posters = (
                select(
                    FrameAsset.video_id.label("video_id"),
                    FrameAsset.id.label("frame_id"),
                    func.row_number().over(
                        partition_by=FrameAsset.video_id,
                        order_by=(
                            case((FrameAsset.status == "selected", 0), else_=1),
                            FrameAsset.frame_index,
                            FrameAsset.id,
                        ),
                    ).label("rank"),
                )
                .where(
                    FrameAsset.lifecycle_status == "active",
                    FrameAsset.video_id.in_(asset_ids),
                )
                .subquery()
            )
            posters = {
                video_id: frame_id
                for video_id, frame_id in session.execute(
                    select(ranked_posters.c.video_id, ranked_posters.c.frame_id)
                    .where(ranked_posters.c.rank == 1)
                )
            }
        batch_rows = list(
            session.scalars(
                select(FrameBatch)
                .where(FrameBatch.collection_id == collection_id)
                .order_by(FrameBatch.created_at.asc())
            )
        )
        batch_ids = [batch.id for batch in batch_rows]
        batch_counts: dict[str, dict[str, int]] = {batch_id: {} for batch_id in batch_ids}
        if batch_ids:
            for batch_id, status, count in session.execute(
                select(FrameAsset.batch_id, FrameAsset.status, func.count(FrameAsset.id))
                .where(FrameAsset.batch_id.in_(batch_ids), FrameAsset.lifecycle_status == "active")
                .group_by(FrameAsset.batch_id, FrameAsset.status)
            ):
                batch_counts[batch_id][status] = int(count)
        preview_frame_ids: list[str] = []
        if overview.latest_batch_id:
            ranked_preview = (
                select(
                    FrameAsset.id.label("frame_id"),
                    func.row_number().over(
                        order_by=(
                            case((FrameAsset.status == "selected", 0), else_=1),
                            FrameAsset.frame_index,
                            FrameAsset.id,
                        )
                    ).label("rank"),
                )
                .where(
                    FrameAsset.batch_id == overview.latest_batch_id,
                    FrameAsset.lifecycle_status == "active",
                )
                .subquery()
            )
            preview_frame_ids = [
                frame_id
                for frame_id in session.scalars(
                    select(ranked_preview.c.frame_id).where(ranked_preview.c.rank <= 8)
                )
            ]

    return VideoCollectionContents(
        collection=overview,
        assets=[
            VideoCollectionAssetSummary(
                id=asset.id,
                original_name=asset.original_name,
                size_bytes=asset.size_bytes,
                kind=_asset_kind(asset.original_name),
                preview_frame_id=posters.get(asset.id),
            )
            for asset in assets
        ],
        asset_total=asset_total,
        asset_page=asset_page,
        asset_page_size=asset_page_size,
        batches=[
            FrameBatchBrief(
                id=batch.id,
                created_at=batch.created_at,
                frame_total=sum(batch_counts[batch.id].values()),
                frame_selected=batch_counts[batch.id].get("selected", 0),
                frame_rejected=batch_counts[batch.id].get("rejected", 0),
                frame_candidate=batch_counts[batch.id].get("candidate", 0),
                interval_seconds=batch.interval_seconds,
                jpeg_quality=batch.jpeg_quality,
                start_seconds=batch.start_seconds,
                end_seconds=batch.end_seconds,
                max_frames=batch.max_frames,
            )
            for batch in batch_rows
        ],
        preview_frame_ids=preview_frame_ids,
    )


def count_dataset_releases(registry: Registry) -> int:
    with session_scope(registry) as session:
        return int(session.scalar(select(func.count()).select_from(DatasetRelease)) or 0)


def list_dataset_releases(
    registry: Registry,
    storage_root: Path | None = None,
    *,
    limit: int | None = None,
    offset: int = 0,
) -> list[DatasetReleaseSummary]:
    # Each row costs one manifest.yaml read below, so paging happens in SQL
    # rather than slicing an already-materialised list.
    with session_scope(registry) as session:
        statement = (
            select(DatasetRelease)
            .order_by(DatasetRelease.created_at.desc())
            .offset(offset)
        )
        if limit is not None:
            statement = statement.limit(limit)
        releases = list(session.scalars(statement))
    result = []
    for release in releases:
        manifest = {}
        if storage_root is not None:
            manifest_path = storage_root / release.release_path / "manifest.yaml"
            if manifest_path.is_file():
                manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
        result.append(DatasetReleaseSummary(
            id=release.id,
            task_id=release.task_id,
            annotation_export_id=release.annotation_export_id,
            display_name=release.display_name or release.task_id,
            version=release.version,
            status=release.status,
            release_path=release.release_path,
            requested_ratios=manifest.get("requested_ratios"),
            actual_ratios=manifest.get("actual_ratios", {}),
            split_counts=manifest.get("split_counts", {}),
            sample_count=manifest.get("sample_count"),
            split_seed=manifest.get("split_seed"),
            grouping_strategy=manifest.get("grouping_strategy"),
            created_at=release.created_at,
        ))
    return result


def registered_video_path(
    registry: Registry,
    storage_root: Path,
    video_id: str,
) -> Path | None:
    with session_scope(registry) as session:
        video = session.get(VideoAsset, video_id)
        stored_path = video.stored_path if video is not None else None
    if stored_path is None:
        return None
    root = storage_root.resolve()
    candidate = (root / stored_path).resolve()
    if candidate != root and root not in candidate.parents:
        return None
    return candidate if candidate.is_file() else None
