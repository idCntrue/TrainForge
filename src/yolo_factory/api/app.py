import os
import asyncio
import tempfile
import json
import logging
import re
import shutil
import threading
import uuid
import hashlib
import yaml
from dataclasses import asdict, replace
from functools import wraps
from pathlib import Path
from typing import Literal
from datetime import datetime, timedelta, timezone

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image, ImageOps
from sqlalchemy import delete, func, select, text

from yolo_factory.api.jobs import job_tracker as fallback_job_tracker, JobStatus, JobTracker
from yolo_factory.api.business_audit import BusinessAuditRoute
from yolo_factory.api.system_status import system_status
from yolo_factory.api.task_metadata import decode_task_classes, encode_task_classes
from yolo_factory.api.queries import (
    dashboard_summary,
    list_dataset_releases,
    list_tasks,
    list_video_collections,
    registered_video_path,
    task_overviews,
    video_collection_contents,
    video_collection_overviews,
    video_collection_overviews_page,
)
from yolo_factory.api.schemas import (
    DashboardSummary,
    DatasetReleaseSummary,
    DatasetReconciliationFindingResponse,
    DatasetReconciliationRegisterRequest,
    TaskOverview,
    TaskSummary,
    TaskCreateRequest,
    TaskUpdateRequest,
    VideoCollectionContents,
    VideoCollectionOverview,
    VideoCollectionOverviewPage,
    VideoCollectionSummary,
    VideoImportRequest,
    FrameExtractRequest,
    FrameAssetSummary,
    FramePageResponse,
    FrameStatusCounts,
    BulkFrameSelection,
    BulkFrameSelectionRequest,
    FrameTrashRequest,
    RecycleMutationRequest,
    RecyclePurgeRequest,
    RejectedPurgeRequest,
    TaskClassExampleResponse,
    TaskClassExampleFromAnnotationRequest,
    TaskClassExampleFromDatasetRequest,
    TaskClassExampleReplaceFromDatasetRequest,
    SamPreviewRequest,
    DuplicateGroupSummary,
    SelectionUpdateRequest,
    AnnotationImportRequest,
    DatasetReleaseRequest,
    TrainingRunCreateRequest,
    WeightMappingCheckRequest,
    TrainingRetryRequest,
    TrainingResumeRequest,
    TrainingRunNoteRequest,
    TrainingRunPage,
    TrainingRunResponse,
    TrainingRunStatusCounts,
    TrainingRunWatch,
    TrainingRunWatchItem,
    ModelVersionCreateRequest,
    ModelVersionResponse,
    ModelGateReportResponse,
    ModelGateRunResponse,
    ModelGateRunDeleteResponse,
    ImportedModelResponse,
    InferenceRunCreateRequest,
    InferenceRunResponse,
    InferenceBatchActionRequest,
    EvaluationRunCreateRequest,
    EvaluationRunResponse,
    NegativeSampleRequest,
    NegativeSampleResponse,
    ThresholdRecommendationResponse,
    AnnotationSyncRequest,
    AnnotationShapeMutationRequest,
    AnnotationStatusRequest,
    AnnotationDetectRequest,
    AnnotationDetectResponse,
    AnnotationShapeStatusRequest,
    AnnotationConfirmAllRequest,
    PrelabelStartRequest,
    PrelabelRunResponse,
    LabelModelResponse,
    AnnotationImageResponse,
    AnnotationImagePageResponse,
    AnnotationSyncResponse,
    AnnotationQualityReportResponse,
    NativeAnnotationExportRequest,
    SamSuggestionRequest,
    SystemStatusResponse,
    DatabaseBackupResponse,
)
from yolo_factory.config.loader import load_system_config, load_task_config
from yolo_factory.config.models import TaskConfig
from yolo_factory.registry.database import create_registry, session_scope
from yolo_factory.operations.lifecycle import ApplicationLifecycle, PeriodicAction, lifespan_for
from yolo_factory.operations.health import OperationalHealthCollector
from yolo_factory.operations.database_backup import DatabaseBackup, DatabaseBackupService
from yolo_factory.registry.models import AnnotationExport, AnnotationImageRecord, AnnotationShapeRecord, BackgroundJobRecord, DatasetRelease, EvaluationRunRecord, InferenceRunRecord, ModelVersionRecord, PrelabelRunRecord, Task, TaskClassExample, TrainingRunRecord, VideoCollection, VideoAsset, FrameBatch, FrameAsset
from yolo_factory.training.executor import ActiveTrainingRunError, LocalTrainingExecutor
from yolo_factory.training.models import TrainingRun, TrainingRunSpec
from yolo_factory.training.repository import ActiveTrainingRunDeletion, InvalidTrainingTransition, ReferencedTrainingRunDeletion, TrainingRunRepository
from yolo_factory.training.details import build_training_details
from yolo_factory.training.resource_policy import (
    InsufficientTrainingMemory,
    InsufficientTrainingStorage,
    TrainingResourcePolicy,
    UnsafeTrainingConfiguration,
)
from yolo_factory.training.resource_snapshot import read_training_memory_snapshot
from yolo_factory.training.resource_cleanup import cleanup_training_resources
from yolo_factory.training.storage_cleanup import cleanup_training_storage
from yolo_factory.training.recovery import plan_safe_retry, resume_point
from yolo_factory.training.presets import resolve_training_preset
from yolo_factory.datasets.quality import analyze_dataset_quality
from yolo_factory.datasets.class_coverage import class_coverage
from yolo_factory.training.weight_mapping import check_weight_mapping
from yolo_factory.training.weight_inspection import inspect_weight_classes
from yolo_factory.common.hashing import sha256_file
from yolo_factory.datasets.reconciliation import DatasetReconciliationError, register_orphan_release, scan_dataset_releases
from yolo_factory.datasets.release_diff import DatasetReleaseComparisonError, compare_dataset_releases
from yolo_factory.models.domain import ModelVersionSpec
from yolo_factory.models.executor import LocalModelGateExecutor, ModelGateCancelled, ModelGateError
from yolo_factory.models.repository import DuplicateModelRegistration, InvalidModelTransition, ModelVersionRepository, PublishedModelDeletion, ReferencedModelDeletion
from yolo_factory.models.release_bundle import ReleaseBundleError, build_release_bundle
from yolo_factory.models.gates import file_metadata
from yolo_factory.models.gate_history import gate_run_directory, list_gate_runs, read_gate_run_result
from yolo_factory.models.imported_inspector import inspect_imported_model
from yolo_factory.models.imported_repository import ImportedModelRepository, ReferencedImportedModelDeletion
from yolo_factory.inference.executor import InferenceExecutionError, LocalInferenceExecutor
from yolo_factory.inference.repository import ActiveInferenceRunDeletion, InferenceRunRepository
from yolo_factory.evaluation.executor import EvaluationExecutionError, LocalEvaluationExecutor
from yolo_factory.evaluation.repository import ActiveEvaluationRunDeletion, EvaluationRunRepository
from yolo_factory.reports import (
    DeliveryReportError,
    build_delivery_report,
    build_report_package,
    content_disposition,
    render_report_html,
    summarize_report,
)
from yolo_factory.common.defaults import DEFAULT_INFERENCE_CONFIDENCE
from yolo_factory.common.operation_guard import ActiveHeavyOperationError, HeavyOperationGuard, LANE_IO
from yolo_factory.common.path_safety import UnsafePathError, validate_path_component
from yolo_factory.common.process_identity import ProcessOwnershipError
from yolo_factory.video.import_service import VIDEO_EXTENSIONS, import_video_collection
from yolo_factory.frames.extractor import extract_interval_frames
from yolo_factory.frames.video_append import append_videos_to_batch
from yolo_factory.frames.deduplication import cached_duplicate_groups
from yolo_factory.frames.image_validation import MAX_IMAGE_BYTES, image_validation_error
from yolo_factory.frames.selection import IMAGE_EXTENSIONS, batch_lock, sync_selection
from yolo_factory.frames.recycle_bin import FrameRecycleBin
from yolo_factory.storage.objects import LocalObjectStorage
from yolo_factory.tasks.class_examples import ALLOWED_EXTENSIONS as CLASS_EXAMPLE_EXTENSIONS
from yolo_factory.tasks.class_examples import MAX_IMAGE_BYTES as CLASS_EXAMPLE_MAX_BYTES
from yolo_factory.tasks.class_examples import THUMBNAIL_SIZE as CLASS_EXAMPLE_THUMBNAIL_SIZE
from yolo_factory.tasks.class_examples import TaskClassExamplesService
from yolo_factory.annotations.package_service import build_roboflow_package
from yolo_factory.annotations.exporter import export_reviewed_annotations
from yolo_factory.annotations.geometry import GeometryError
from yolo_factory.annotations.repository import AnnotationConflict, AnnotationRepository, AnnotationSourceUnavailable, InvalidAnnotationTransition
from yolo_factory.annotations.quality import analyze_annotation_quality
from yolo_factory.annotations.sam_executor import LocalSamExecutor, SamExecutionError
from yolo_factory.labeling.detector import DetectorExecutionError, LocalDetectorExecutor
from yolo_factory.labeling.mapping import build_class_mapping
from yolo_factory.labeling.prelabel import PrelabelError, PrelabelService
from yolo_factory.labeling.repository import PrelabelRunRepository, adoption_stats
from yolo_factory.auth.bootstrap import bootstrap_super_admin
from yolo_factory.auth.dependencies import require_operator, require_session
from yolo_factory.auth.middleware import (
    AuthSecurityMiddleware,
    EarlyAuthMiddleware,
    trusted_origins_from_environment,
    trusted_proxy_networks_from_environment,
)
from yolo_factory.auth.router import register_auth_routes
from yolo_factory.auth.service import AuthService, AuthSettings
from yolo_factory import APP_VERSION
from yolo_factory.ai.review import AiReviewService
from yolo_factory.ai.router import register_ai_review_routes, register_ai_routes
from yolo_factory.ai.service import AiConnectionService, secret_box_for
from yolo_factory.feedback import service as feedback_service
from yolo_factory.feedback.releases import ensure_current_release
from yolo_factory.feedback.router import register_feedback_routes, resolve_actor
from yolo_factory.hard_examples.router import register_hard_example_routes

project_root = Path(__file__).resolve().parents[3]


def _default_storage_root() -> Path:
    config_path = Path(
        os.environ.get("YOLO_FACTORY_SYSTEM_CONFIG", "configs/system.yaml")
    )
    return load_system_config(config_path).storage_root


def _cors_allowed_origins(environment=os.environ) -> list[str]:
    return [
        origin.strip()
        for origin in environment.get("CORS_ALLOWED_ORIGINS", "").split(",")
        if origin.strip()
    ]


def _auth_enabled(override: bool | None, environment=os.environ) -> bool:
    if override is not None:
        return override
    # Test-only escape hatch. Production environments must not set both values.
    if (
        environment.get("YOLO_FACTORY_ENV") == "test"
        and environment.get("YOLO_FACTORY_AUTH_DISABLED") == "1"
    ):
        return False
    return True


def _api_docs_enabled(environment=os.environ) -> bool:
    return (environment.get("YOLO_FACTORY_ENABLE_API_DOCS") or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _upload_byte_limit(environment=os.environ) -> int:
    raw = environment.get("YOLO_FACTORY_MAX_UPLOAD_BYTES", str(20 * 1024**3))
    try:
        limit = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("YOLO_FACTORY_MAX_UPLOAD_BYTES must be a positive integer") from exc
    if limit <= 0:
        raise ValueError("YOLO_FACTORY_MAX_UPLOAD_BYTES must be a positive integer")
    return limit


# Artifact download endpoints are reachable by every signed-in user, so they
# must never hand out the registry database, the Fernet key that protects stored
# AI credentials, or any dotfile.  Everything else under the storage root
# (training plots, weights, exported ONNX, frame images) stays downloadable.
_SERVABLE_BLOCKED_ROOTS = frozenset({"registry"})
_SERVABLE_ALLOWED_ROOTS = frozenset({
    "training-runs", "model-weights", "models", "model-versions", "imported-models",
    "frame-batches", "dataset-releases", "inference-runs", "evaluations", "evaluation-runs",
    "reports", "delivery-reports", "raw-videos", "imports", "annotation-exports",
    "task-class-examples", "thumbnails", "video-collections",
})
_SERVABLE_BLOCKED_SUFFIXES = frozenset(
    {".db", ".db-wal", ".db-shm", ".sqlite", ".sqlite3", ".key", ".pem", ".env"}
)


def _servable_path(root: Path, path: str) -> Path:
    """Resolve a client-supplied path and reject anything not meant for download."""
    requested = Path(path).expanduser()
    candidate = requested.resolve() if requested.is_absolute() else (root / requested).resolve()
    try:
        relative = candidate.relative_to(root)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="artifact is outside the storage root") from exc
    if not relative.parts or relative.parts[0] not in _SERVABLE_ALLOWED_ROOTS:
        raise HTTPException(status_code=403, detail="artifact path is not downloadable")
    if relative.parts and relative.parts[0] in _SERVABLE_BLOCKED_ROOTS:
        raise HTTPException(status_code=403, detail="artifact path is not downloadable")
    if any(part.startswith(".") for part in relative.parts):
        raise HTTPException(status_code=403, detail="artifact path is not downloadable")
    if candidate.suffix.lower() in _SERVABLE_BLOCKED_SUFFIXES:
        raise HTTPException(status_code=403, detail="artifact path is not downloadable")
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="artifact not found")
    return candidate


def _resume_point(run) -> Path | None:
    """Find the last.pt a run can still be continued from, if one survived.

    A checkpoint that already finished all its epochs is not resumable:
    ultralytics strips the optimizer state at the end, so "resume" on it would
    quietly start a brand-new training instead.
    """
    return resume_point(run)


def frame_extract_param_error(
    *,
    interval: float,
    quality: int,
    start_seconds: float | None,
    end_seconds: float | None,
    max_frames: int | None,
) -> str | None:
    """Validate extraction settings once, so every entry point agrees."""
    if interval <= 0:
        return "frame interval must be positive"
    if not 1 <= quality <= 100:
        return "JPEG quality must be between 1 and 100"
    if start_seconds is not None and start_seconds < 0:
        return "start_seconds must not be negative"
    if end_seconds is not None and end_seconds <= (start_seconds or 0):
        return "end_seconds must be greater than start_seconds"
    if max_frames is not None and max_frames < 1:
        return "max_frames must be at least 1"
    return None


def bg_video_import(job_id: str, args: dict):
    task_id = args["task_id"]
    collection_id = args["collection_id"]
    source_dir = Path(args["source_dir"])
    storage_root = args["storage_root"]
    registry = args["registry"]
    task_config = args["task_config"]
    tracker = args.get("job_tracker", fallback_job_tracker)

    # Register task first
    with session_scope(registry) as session:
        existing = session.get(Task, task_id)
        classes_json = encode_task_classes(task_config.classes, task_config.class_display_names)
        if existing is None:
            session.add(Task(
                id=task_id,
                task_type=task_config.task_type,
                annotation_format=task_config.annotation_format,
                classes_json=classes_json
            ))

    tracker.update_job(job_id, progress=1.0, message="正在归档视频...")
    try:
        import_result = import_video_collection(task_id, collection_id, source_dir, storage_root, registry)
    finally:
        if args.get("cleanup_source"):
            shutil.rmtree(source_dir, ignore_errors=True)

    if args.get("extract"):
        if import_result.imported_count == 0:
            # Every uploaded file was a duplicate of an existing video; there is
            # nothing new to extract, and failing here would misreport success.
            tracker.update_job(
                job_id,
                progress=100.0,
                message=f"没有新增视频（{import_result.duplicate_count} 个重复），跳过抽帧",
            )
            return
        with batch_lock(storage_root, args["batch_id"]):
            run_frame_extract(
                job_id,
                tracker=tracker,
                collection_id=collection_id,
                batch_id=args["batch_id"],
                task_id=task_id,
                storage_root=storage_root,
                registry=registry,
                interval=args.get("interval", 1.0),
                quality=args.get("quality", 95),
                start_seconds=args.get("start_seconds"),
                end_seconds=args.get("end_seconds"),
                max_frames=args.get("max_frames"),
            )


def bg_frame_extract(job_id: str, args: dict):
    with batch_lock(args["storage_root"], args["batch_id"]):
        run_frame_extract(
            job_id,
            tracker=args.get("job_tracker", fallback_job_tracker),
            collection_id=args["collection_id"],
            batch_id=args["batch_id"],
            task_id=args["task_id"],
            storage_root=args["storage_root"],
            registry=args["registry"],
            interval=args["interval"],
            quality=args["quality"],
            start_seconds=args.get("start_seconds"),
            end_seconds=args.get("end_seconds"),
            max_frames=args.get("max_frames"),
        )


def run_frame_extract(
    job_id: str,
    *,
    tracker,
    collection_id: str,
    batch_id: str,
    task_id: str,
    storage_root: Path,
    registry,
    interval: float,
    quality: int,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
    max_frames: int | None = None,
) -> int:
    """Extract frames for one collection and record the settings on the batch."""
    with session_scope(registry) as session:
        assets = list(session.execute(
            select(VideoAsset.id, VideoAsset.stored_path, VideoAsset.sha256, VideoAsset.original_name)
            .where(VideoAsset.collection_id == collection_id)
        ).all())
        # Image appends share the collection but must not be opened as videos.
        videos = [(asset_id, path, digest) for asset_id, path, digest, name in assets
                  if Path(name).suffix.lower() in VIDEO_EXTENSIONS]

    if not videos:
        raise ValueError(f"no videos in collection: {collection_id}")

    batch_dir = storage_root / "frame-batches" / task_id / batch_id
    candidates_dir = batch_dir / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = batch_dir / "manifest.yaml"

    with session_scope(registry) as session:
        batch = session.get(FrameBatch, batch_id)
        if batch is None:
            session.add(FrameBatch(
                id=batch_id,
                collection_id=collection_id,
                manifest_path=manifest_path.relative_to(storage_root).as_posix(),
                interval_seconds=interval,
                jpeg_quality=quality,
                start_seconds=start_seconds,
                end_seconds=end_seconds,
                max_frames=max_frames,
            ))
        elif batch.collection_id != collection_id:
            raise ValueError("frame batch belongs to another collection")

    total = len(videos)
    all_frames = []
    sha256_to_db_id = {sha256: video_db_id for video_db_id, _, sha256 in videos}
    staging = storage_root / ".operations" / "frame-extract" / uuid.uuid4().hex
    staging.mkdir(parents=True, exist_ok=True)
    moved_paths: list[Path] = []
    old_manifest = manifest_path.read_bytes() if manifest_path.is_file() else None
    manifest_saved = False
    try:
        for idx, (video_db_id, stored_path, sha256) in enumerate(videos):
            full_video_path = storage_root / stored_path
            tracker.update_job(job_id, progress=round((idx / total) * 90.0, 1), message=f"正在抽帧视频 ({idx + 1}/{total}): {full_video_path.name}")
            all_frames.extend(extract_interval_frames(full_video_path, staging, collection_id, video_db_id, interval, quality,
                start_seconds=start_seconds, end_seconds=end_seconds, max_frames=max_frames))
        tracker.update_job(job_id, progress=90.0, message="正在注册帧文件到数据库...")
        manifest = {
            "task_id": task_id, "batch_id": batch_id, "collection_id": collection_id,
            "source": "video-frames", "interval_seconds": interval, "jpeg_quality": quality,
            "start_seconds": start_seconds, "end_seconds": end_seconds, "max_frames": max_frames,
            "frame_count": len(all_frames),
            "videos": [{"video_id": video_db_id, "stored_path": stored_path, "sha256": sha256} for video_db_id, stored_path, sha256 in videos],
        }
        with session_scope(registry) as session:
            batch = session.get(FrameBatch, batch_id)
            batch.interval_seconds = interval
            batch.jpeg_quality = quality
            batch.start_seconds = start_seconds
            batch.end_seconds = end_seconds
            batch.max_frames = max_frames
            for f_idx, frame in enumerate(all_frames):
                frame_id = f"frame-{batch_id}-{frame.sha256[:16]}-{f_idx}"
                video_db_id = sha256_to_db_id.get(frame.source_video_sha256)
                if session.get(FrameAsset, frame_id) is not None or video_db_id is None:
                    continue
                destination = candidates_dir / frame.path.name
                if destination.exists():
                    raise ValueError(f"frame destination already exists: {destination.name}")
                frame.path.replace(destination)
                moved_paths.append(destination)
                storage_key = destination.resolve().relative_to(storage_root.resolve()).as_posix()
                session.add(FrameAsset(id=frame_id, batch_id=batch_id, video_id=video_db_id, stored_path=storage_key,
                    sha256=frame.sha256, timestamp_ms=frame.timestamp_ms, frame_index=frame.frame_index,
                    status="candidate", storage_key=storage_key, size_bytes=destination.stat().st_size))
            temporary = manifest_path.with_name(f".{manifest_path.name}.{uuid.uuid4().hex}.tmp")
            try:
                temporary.write_text(yaml.safe_dump(manifest, allow_unicode=True, sort_keys=False), encoding="utf-8")
                os.replace(temporary, manifest_path)
                manifest_saved = True
            finally:
                temporary.unlink(missing_ok=True)
        return len(all_frames)
    except Exception:
        for path in moved_paths:
            path.unlink(missing_ok=True)
        if manifest_saved:
            if old_manifest is None:
                manifest_path.unlink(missing_ok=True)
            else:
                manifest_path.write_bytes(old_manifest)
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)



def bg_append_batch_videos(job_id: str, args: dict):
    tracker = args.get("job_tracker", fallback_job_tracker)
    source_dir = Path(args["source_dir"])
    try:
        with batch_lock(args["storage_root"], args["batch_id"]):
            result = append_videos_to_batch(
                args["batch_id"],
                source_dir,
                args["storage_root"],
                args["registry"],
                interval=args["interval"],
                quality=args["quality"],
                start_seconds=args.get("start_seconds"),
                end_seconds=args.get("end_seconds"),
                max_frames=args.get("max_frames"),
            )
        payload = asdict(result)
        tracker.update_job(
            job_id,
            progress=95.0,
            message=(
                f"已追加 {result.imported_video_count} 个视频、"
                f"{result.created_frame_count} 张待筛选图片"
            ),
            payload=payload,
        )
    finally:
        shutil.rmtree(source_dir, ignore_errors=True)


def _can_resume_run(run: TrainingRun) -> bool:
    """Whether the UI should offer "continue from checkpoint" for this run."""
    if run.status not in {"failed", "interrupted"}:
        return False
    return _resume_point(run) is not None


def _training_response(run: TrainingRun) -> TrainingRunResponse:
    # Older runs recorded one epoch past the requested count; never report a
    # completed run as "289 / 288" to any client.
    epoch = run.epoch
    if epoch is not None and run.spec.epochs and epoch > run.spec.epochs:
        epoch = run.spec.epochs
    return TrainingRunResponse(
        id=run.id,
        name=run.spec.name,
        task_type=run.spec.task_type,
        dataset_release_id=run.spec.dataset_release_id,
        base_model=run.spec.base_model,
        epochs=run.spec.epochs,
        batch=run.spec.batch,
        image_size=run.spec.image_size,
        device=run.spec.device,
        status=run.status,
        progress=run.progress,
        phase=run.phase,
        message=run.message,
        pid=run.pid,
        run_directory=run.run_directory,
        created_at=run.created_at,
        updated_at=run.updated_at,
        finished_at=run.finished_at,
        exit_code=run.exit_code,
        selected_classes=list(run.spec.selected_classes),
        class_aliases=run.spec.class_aliases,
        epoch=epoch,
        total_epochs=run.total_epochs,
        metrics=run.metrics,
        artifacts=run.artifacts,
        source_run_id=run.spec.source_run_id,
        execution_mode=run.spec.execution_mode,
        retry_strategy=run.spec.retry_strategy,
        preset_id=run.spec.preset_id,
        patience=run.spec.patience,
        optimizer=run.spec.optimizer,
        close_mosaic=run.spec.close_mosaic,
        augment_profile=run.spec.augment_profile,
        augmentation=run.spec.augmentation,
        lr0=run.spec.lr0,
        seed=run.spec.seed,
        deterministic=run.spec.deterministic,
        note=run.note,
        can_resume=_can_resume_run(run),
        warnings=list(run.spec.warnings),
    )


_ARTIFACT_METADATA_CACHE: dict[tuple[str, int, int], dict] = {}
_ARTIFACT_METADATA_CACHE_LIMIT = 512


def _artifact_response(path_value: str) -> dict:
    path = Path(path_value).resolve()
    if not path.is_file():
        return {"path": str(path), "exists": False, "size_bytes": 0, "sha256": ""}
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    cached = _ARTIFACT_METADATA_CACHE.get(key)
    if cached is None:
        # Hashing a PT/ONNX artifact costs hundreds of milliseconds; caching by
        # (path, size, mtime) keeps list endpoints fast and still refreshes when
        # the file on disk changes.
        cached = {**file_metadata(path), "exists": True}
        if len(_ARTIFACT_METADATA_CACHE) >= _ARTIFACT_METADATA_CACHE_LIMIT:
            _ARTIFACT_METADATA_CACHE.clear()
        _ARTIFACT_METADATA_CACHE[key] = cached
    return dict(cached)


def _model_response(model) -> ModelVersionResponse:
    artifacts = {key: dict(value) for key, value in model.artifacts.items()}
    artifacts.setdefault("pt", _artifact_response(model.spec.pt_path))
    for key, artifact in artifacts.items():
        path_value = artifact.get("path") if isinstance(artifact, dict) else None
        if path_value:
            artifacts[key] = {**artifact, **_artifact_response(path_value)}
    return ModelVersionResponse(
        id=model.id,
        name=model.spec.name,
        version=model.spec.version,
        task_type=model.spec.task_type,
        training_run_id=model.spec.training_run_id,
        dataset_release_id=model.spec.dataset_release_id,
        selected_classes=list(model.spec.selected_classes),
        class_aliases=model.spec.class_aliases,
        metrics=model.spec.metrics,
        status=model.status,
        gates=model.gates,
        artifacts=artifacts,
        environment=model.environment,
        gate_report_path=model.gate_report_path,
        quality_report=model.spec.quality_report,
        created_at=model.created_at,
        updated_at=model.updated_at,
        published_at=model.published_at,
        archived_at=model.archived_at,
    )


def _cuda_available() -> bool:
    """Is a CUDA device usable from this process?

    Ask torch first: on Windows the driver exposes no ``/dev/nvidia0`` node, so
    checking the Linux device file alone reports "no GPU" on a machine whose
    torch build sees the card. The device node stays as a fallback for GPU
    containers whose torch is a CPU build.
    """
    try:
        import torch
    except Exception:  # noqa: BLE001 - a broken torch install is not a GPU
        return Path("/dev/nvidia0").exists()
    try:
        if torch.cuda.is_available():
            return True
    except Exception:  # noqa: BLE001 - driver probing must never break inference
        pass
    return Path("/dev/nvidia0").exists()


def _pt_inference_device() -> str:
    """Resolve the device for PT inference, failing fast when no GPU is present.

    torch CPU inference needs several hundred MB of RSS; on the 2-core / 1 GiB
    deployment it gets the api container OOM-killed (verified). Rejecting the
    request up front is far better than killing the service mid-run.
    """
    override = os.environ.get("YOLO_FACTORY_INFERENCE_DEVICE", "").strip()
    if override:
        return override
    if _cuda_available():
        return "cuda:0"
    raise HTTPException(
        status_code=409,
        detail=(
            "当前服务器没有可用的 CUDA 设备，PT 推理在这里跑不了（内存会爆）。"
            "请把“推理制品”切换为 ONNX（CPU 推理），或在带 GPU 的本机跑 PT。"
        ),
    )


_ITEM_MARKER = b'"source":'
_DETECTION_MARKER = b'"confidence":'
_SPEED_PATTERN = re.compile(rb'"inference":\s*([0-9.eE+-]+)')
_VIDEO_RESULT_SCAN_CACHE: dict[tuple[str, int, int], dict] = {}
_MIXED_RESULT_SCAN_CACHE: dict[tuple[str, int, int], dict] = {}


def _scan_video_result(path: Path) -> dict:
    """Count frames/detections in a video result.json without loading it.

    A 3521-frame video result is 60 MB; json.loads on it spikes memory and makes
    the detail request take tens of seconds over a slow link. The viewer only
    needs the totals, so stream the file and count marker keys instead.
    """
    item_count = 0
    detection_count = 0
    speed_total = 0.0
    speed_count = 0
    carry = b""
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1 << 20)
            if not chunk:
                break
            data = carry + chunk
            head, carry = data[:-32], data[-32:]
            item_count += head.count(_ITEM_MARKER)
            detection_count += head.count(_DETECTION_MARKER)
            for match in _SPEED_PATTERN.finditer(head):
                try:
                    speed_total += float(match.group(1))
                    speed_count += 1
                except ValueError:
                    pass
    return {
        "item_count": item_count,
        "detection_count": detection_count,
        "average_inference_ms": (speed_total / speed_count) if speed_count else None,
    }


def _video_result_summary(run: dict) -> dict:
    result_path = Path(run["result_path"])
    stat = result_path.stat()
    key = (str(result_path), stat.st_mtime_ns, stat.st_size)
    summary = _VIDEO_RESULT_SCAN_CACHE.get(key)
    if summary is None:
        summary = _scan_video_result(result_path)
        if len(_VIDEO_RESULT_SCAN_CACHE) > 64:
            _VIDEO_RESULT_SCAN_CACHE.clear()
        _VIDEO_RESULT_SCAN_CACHE[key] = summary
    media: list[str] = []
    if run.get("output_directory"):
        # runner 把标注视频写到 <run_dir>/outputs/annotated/（见 inference/runner.py）
        annotated = Path(run["output_directory"]) / "outputs" / "annotated"
        if annotated.is_dir():
            media = sorted(str(item) for item in annotated.rglob("*") if item.is_file())
    return {
        "run_id": run["id"],
        "runtime": run["runtime"],
        "mode": run["mode"],
        "media": media,
        "items": [],
        "items_truncated": True,
        **summary,
    }


def _inference_response(run: dict, *, include_result: bool = True, include_items: bool = True) -> InferenceRunResponse:
    result = None
    if include_result and run["result_path"]:
        result_path = Path(run["result_path"])
        if result_path.is_file():
            if run.get('mode') == 'mixed' and (not include_items or result_path.stat().st_size > 1024 * 1024):
                from yolo_factory.inference.result_stream import summarize_mixed
                stat = result_path.stat()
                key = (str(result_path), stat.st_mtime_ns, stat.st_size)
                try:
                    if key not in _MIXED_RESULT_SCAN_CACHE:
                        summary = summarize_mixed(result_path, run)
                        if len(_MIXED_RESULT_SCAN_CACHE) >= 16:
                            _MIXED_RESULT_SCAN_CACHE.clear()
                        _MIXED_RESULT_SCAN_CACHE[key] = summary
                    result = _MIXED_RESULT_SCAN_CACHE[key]
                except (OSError, ValueError, TypeError) as exc:
                    raise HTTPException(status_code=409, detail='推理结果文件损坏或无法读取') from exc
            elif run.get("mode") == "video" and not include_items:
                result = _video_result_summary(run)
            else:
                try:
                    result = json.loads(result_path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise HTTPException(status_code=409, detail='推理结果文件损坏或无法读取') from exc
    return InferenceRunResponse(**run, result=result)


def _evaluation_response(run: dict, *, include_result: bool = True) -> EvaluationRunResponse:
    result = None
    if include_result and run.get("result_path"):
        result_path = Path(run["result_path"])
        if result_path.is_file():
            try:
                payload = json.loads(result_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                payload = None
            if isinstance(payload, dict):
                result = payload.get("result", payload)
    return EvaluationRunResponse(**run, result=result)


def _latest_threshold_evaluation(evaluation_repository, model_id: str) -> dict | None:
    for run in evaluation_repository.list(
        kind="threshold", status="completed", model_version_id=model_id, limit=20
    ):
        if not run.get("result_path"):
            continue
        try:
            payload = json.loads(Path(run["result_path"]).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        result = payload.get("result", payload) if isinstance(payload, dict) else None
        if isinstance(result, dict) and result.get("best"):
            return {"run": run, "result": result}
    return None


def _imported_model_response(model) -> ImportedModelResponse:
    return ImportedModelResponse(
        id=model.id, name=model.name, task_type=model.task_type,
        artifact_format=model.artifact_format, original_name=model.original_name,
        artifact=_artifact_response(model.artifact_path), status=model.status,
        class_names=list(model.class_names), created_at=model.created_at,
        updated_at=model.updated_at,
    )


def _thumbnail_response(
    root: Path,
    source_path: Path,
    cache_key: str,
    *,
    cache_group: str,
    size: tuple[int, int],
) -> FileResponse:
    """Serve a cached JPEG thumbnail, generating it on first use."""
    cache_dir = root / "thumbnails" / cache_group
    cache_path = cache_dir / f"{hashlib.sha256(cache_key.encode('utf-8')).hexdigest()}.jpg"
    if not cache_path.is_file():
        cache_dir.mkdir(parents=True, exist_ok=True)
        temporary_path = cache_path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        try:
            with Image.open(source_path) as source:
                thumbnail = ImageOps.exif_transpose(source)
                thumbnail.thumbnail(size)
                if thumbnail.mode != "RGB":
                    thumbnail = thumbnail.convert("RGB")
                thumbnail.save(temporary_path, format="JPEG", quality=82, optimize=True)
            temporary_path.replace(cache_path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
    return FileResponse(cache_path, media_type="image/jpeg")


_CLASS_EXAMPLE_MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


def _class_example_response(example: TaskClassExample) -> TaskClassExampleResponse:
    return TaskClassExampleResponse(
        id=example.id,
        task_id=example.task_id,
        class_key=example.class_key,
        caption=example.caption,
        shapes=json.loads(example.shapes_json),
        sort_order=example.sort_order,
        created_at=example.created_at,
        thumbnail_url=f"/api/task-class-examples/{example.id}/thumbnail",
        image_url=f"/api/task-class-examples/{example.id}/image",
    )


def _annotation_response(image) -> AnnotationImageResponse:
    return AnnotationImageResponse(
        frame_id=image.frame_id, task_id=image.task_id, task_type=image.task_type,
        image_path=image.image_path, width=image.width, height=image.height,
        status=image.status, revision=image.revision, classes=list(image.classes),
        shapes=[{"id": shape.id, "class_id": shape.class_id, "class_name": shape.class_name, "shape_type": shape.shape_type, "coordinates": list(shape.coordinates), "source": shape.source, "status": shape.status, "confidence": shape.confidence, "model_source": shape.model_source, "created_at": shape.created_at, "updated_at": shape.updated_at} for shape in image.shapes],
        created_at=image.created_at, updated_at=image.updated_at,
        source_name=image.source_name, frame_index=image.frame_index, timestamp_ms=image.timestamp_ms,
    )


def create_app(
    storage_root: Path | None = None,
    *,
    task_config_dir: Path | None = None,
    training_engine: str = "ultralytics",
    training_step_seconds: float = 0.15,
    model_gate_executor=None,
    inference_executor=None,
    evaluation_executor=None,
    sam_executor=None,
    detector_executor=None,
    prelabel_runner_factory=None,
    training_resource_policy: TrainingResourcePolicy | None = None,
    training_disk_usage=shutil.disk_usage,
    training_storage_cleanup=cleanup_training_storage,
    training_memory_snapshot=read_training_memory_snapshot,
    training_resource_cleanup=cleanup_training_resources,
    imported_model_inspector=inspect_imported_model,
    operational_health_collector: OperationalHealthCollector | None = None,
    database_backup_service: DatabaseBackupService | None = None,
    auth_enabled: bool | None = None,
) -> FastAPI:
    root = (storage_root or _default_storage_root()).resolve()
    max_upload_bytes = _upload_byte_limit()
    default_task_configs = Path(
        os.environ.get("YOLO_FACTORY_TASK_CONFIG_DIR", project_root / "configs" / "tasks")
    )
    task_configs = (task_config_dir or default_task_configs).resolve()
    database_path = root / "registry" / "factory.db"
    registry = create_registry(database_path)
    job_tracker = JobTracker(registry)
    authentication_enabled = _auth_enabled(auth_enabled)
    auth_service = AuthService(registry, settings=AuthSettings.from_environment(os.environ))
    docs_enabled = _api_docs_enabled()
    app = FastAPI(
        title="YOLO Model Factory",
        version=APP_VERSION,
        dependencies=[Depends(require_session)] if authentication_enabled else [],
        docs_url="/docs" if docs_enabled else None,
        redoc_url="/redoc" if docs_enabled else None,
        openapi_url="/openapi.json" if docs_enabled else None,
    )
    app.router.route_class = BusinessAuditRoute
    app.state.storage_root = root
    app.state.registry = registry
    app.state.job_tracker = job_tracker
    app.state.auth = auth_service
    app.state.auth_enabled = authentication_enabled
    if authentication_enabled:
        bootstrap_super_admin(auth_service)
    else:
        # The feedback board needs a stable author identity even when login is
        # switched off for local use.
        feedback_service.ensure_local_actor(registry)
    # Every running version gets its own board. The board is shown to Chinese
    # readers, so the Chinese changelog wins when the image ships one.
    changelog = project_root / "CHANGELOG.zh.md"
    if not changelog.is_file():
        changelog = project_root / "CHANGELOG.md"
    app.state.feedback_release = ensure_current_release(
        registry, APP_VERSION, changelog
    )
    register_auth_routes(app)
    register_feedback_routes(app)
    # Per-user AI endpoints live in their own encrypted table; the service is
    # created here so the key file is provisioned before the first request.
    app.state.ai_connections = AiConnectionService(registry, secret_box_for(root))
    register_ai_routes(app)
    object_storage = LocalObjectStorage(root)
    recycle_bin = FrameRecycleBin(registry, object_storage, operations_root=root / "recycle-bin" / "operations")
    app.state.recycle_bin = recycle_bin
    class_examples = TaskClassExamplesService(registry, root)
    app.state.class_examples = class_examples
    heavy_operation_guard = HeavyOperationGuard(registry)
    app.state.heavy_operation_guard = heavy_operation_guard
    training_repository = TrainingRunRepository(registry)
    resource_policy = training_resource_policy or TrainingResourcePolicy.from_environment(os.environ)
    training_executor = LocalTrainingExecutor(
        training_repository,
        root,
        engine=training_engine,
        simulation_step_seconds=training_step_seconds,
        resource_policy=resource_policy,
        lease_guard=heavy_operation_guard,
    )
    app.state.training_repository = training_repository
    app.state.training_executor = training_executor

    _training_progress_lock = threading.Lock()
    _training_progress_logger = logging.getLogger(__name__)

    def sync_active_training_progress() -> None:
        """Pull runner-written progress into the registry before serving reads.

        The runner only appends events to progress.jsonl; nothing else writes
        them back to the registry, so without this the API keeps returning the
        progress recorded when the run started and the UI looks frozen.
        """
        if not _training_progress_lock.acquire(timeout=5):
            return
        try:
            for status in ("running", "evaluating", "exporting", "verifying"):
                for run in training_repository.list(status=status):
                    try:
                        training_executor.refresh(run.id)
                    except Exception:
                        _training_progress_logger.warning(
                            "could not sync progress for training run %s", run.id, exc_info=True
                        )
        except Exception:
            _training_progress_logger.warning("training progress sync skipped", exc_info=True)
        finally:
            _training_progress_lock.release()

    def prepare_training_storage() -> None:
        try:
            app.state.last_training_cleanup = training_storage_cleanup(root)
        except Exception as exc:
            app.state.last_training_cleanup = {"errors": (str(exc),)}
        resource_policy.validate_free_disk(root, usage=training_disk_usage)
        if training_engine == "ultralytics":
            resource_policy.validate_memory_snapshot(training_memory_snapshot())
    model_repository = ModelVersionRepository(registry)
    imported_model_repository = ImportedModelRepository(registry)
    gate_executor = model_gate_executor or LocalModelGateExecutor(
        root,
        timeout_seconds=float(os.environ.get("MODEL_GATE_TIMEOUT_SECONDS", "1200")),
    )
    app.state.model_repository = model_repository
    app.state.imported_model_repository = imported_model_repository
    app.state.model_gate_executor = gate_executor
    inference_repository = InferenceRunRepository(registry)
    local_inference_executor = inference_executor or LocalInferenceExecutor(
        inference_repository, root, lease_guard=heavy_operation_guard
    )
    def recover_inference_runs() -> None:
        if hasattr(local_inference_executor, "recover_stale_runs"):
            local_inference_executor.recover_stale_runs()

    evaluation_repository = EvaluationRunRepository(registry)
    local_evaluation_executor = evaluation_executor or LocalEvaluationExecutor(
        evaluation_repository, root, lease_guard=heavy_operation_guard
    )

    def recover_evaluation_runs() -> None:
        if hasattr(local_evaluation_executor, "recover_stale_runs"):
            local_evaluation_executor.recover_stale_runs()

    def training_watchdog_seconds() -> float:
        try:
            seconds = float(os.environ.get("TRAINING_WATCHDOG_INTERVAL_SECONDS", "60"))
        except ValueError:
            seconds = 60.0
        return seconds if seconds > 0 else 60.0

    lifecycle = ApplicationLifecycle(
        startup_actions=[
            job_tracker.recover_interrupted,
            job_tracker.purge_expired,
            training_executor.recover_stale_runs,
            recover_inference_runs,
            recover_evaluation_runs,
            auth_service.revoke_expired_sessions,
        ],
        periodic_actions=[
            PeriodicAction("frame-recycle-cleanup", 24 * 60 * 60, lambda: recycle_bin.purge_expired(limit=100)),
            PeriodicAction("auth-session-cleanup", 60 * 60, auth_service.revoke_expired_sessions),
            PeriodicAction("auth-history-retention", 24 * 60 * 60, auth_service.purge_history),
            # A runner that dies while the API stays up used to leave its run
            # `running` until someone restarted the service; poll active runs
            # even when no browser is open so the status settles on its own.
            PeriodicAction("training-runner-watchdog", training_watchdog_seconds(), sync_active_training_progress),
        ],
    )
    app.state.lifecycle = lifecycle
    app.router.lifespan_context = lifespan_for(lifecycle)
    app.state.inference_repository = inference_repository
    app.state.inference_executor = local_inference_executor
    app.state.evaluation_repository = evaluation_repository
    app.state.evaluation_executor = local_evaluation_executor
    annotation_repository = AnnotationRepository(registry, object_storage)
    app.state.annotation_repository = annotation_repository
    # Review calls go through the user's own AI connection; results are advice
    # stored per frame and never applied to the annotation automatically.
    app.state.ai_reviews = AiReviewService(
        registry, app.state.ai_connections, annotation_repository
    )
    register_ai_review_routes(app)
    local_sam_executor = sam_executor or LocalSamExecutor(root)
    app.state.sam_executor = local_sam_executor
    local_detector_executor = detector_executor or LocalDetectorExecutor()
    app.state.detector_executor = local_detector_executor

    def release_warm_models() -> None:
        """Drop in-process model caches before a subprocess needs the memory.

        Both caches stay warm between requests for interactive use, but the
        800 MB host cannot hold a warm SAM/detector plus a training or gate
        subprocess.  This drops the live references; whether RSS actually
        falls depends on the allocator (Linux returns large mmap-backed
        weights on free, Windows keeps the heap mapped — measured <1 MB).
        """
        for executor in (local_detector_executor, local_sam_executor):
            unload = getattr(executor, "unload", None)
            if callable(unload):
                unload()

    app.state.release_warm_models = release_warm_models
    prelabel_run_repository = PrelabelRunRepository(registry)
    prelabel_service = PrelabelService(
        registry=registry,
        storage_root=root,
        job_tracker=job_tracker,
        annotation_repository=annotation_repository,
        model_repository=model_repository,
        imported_model_repository=imported_model_repository,
        run_repository=prelabel_run_repository,
        runner_factory=prelabel_runner_factory,
        lease_guard=heavy_operation_guard,
    )
    app.state.prelabel_service = prelabel_service
    app.state.prelabel_run_repository = prelabel_run_repository

    model_work_labels = {"training": "训练", "inference": "推理", "prelabel": "批量预标注"}

    def competing_model_work(*, include_prelabel: bool = True) -> str | None:
        """Name the background job that already owns the model memory budget.

        The executors now hold the compute lease for the subprocess lifetime,
        so the guard blocks first.  This stays as a second gate for the short
        window where a run is recorded but its lease is not taken yet (a
        ``queued`` inference run), and it gives the Chinese wording the
        annotation screens show.
        """
        if any(
            run.status in {"running", "evaluating", "exporting", "verifying"}
            for run in training_repository.list()
        ):
            return "training"
        if any(run["status"] in {"queued", "running"} for run in inference_repository.list()):
            return "inference"
        if include_prelabel and prelabel_service.has_active_run():
            return "prelabel"
        return None

    async def save_uploaded_file(upload: UploadFile, destination: Path, *, enforce_limit: bool = True) -> int:
        destination.parent.mkdir(parents=True, exist_ok=True)
        bytes_written = 0
        try:
            with destination.open("xb") as stream:
                while chunk := await upload.read(1024 * 1024):
                    if enforce_limit and bytes_written + len(chunk) > max_upload_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"upload exceeds configured {max_upload_bytes} byte limit",
                        )
                    stream.write(chunk)
                    bytes_written += len(chunk)
        except Exception:
            destination.unlink(missing_ok=True)
            raise
        finally:
            await upload.close()
        return bytes_written

    def safe_upload_name(upload: UploadFile, allowed_extensions: set[str], kind: str) -> str:
        raw_name = upload.filename or ""
        normalized = raw_name.replace("\\", "/")
        filename = Path(normalized).name
        if not filename or filename != normalized:
            raise HTTPException(status_code=422, detail=f"{kind} filename must not contain a path")
        if Path(filename).suffix.lower() not in allowed_extensions:
            raise HTTPException(status_code=422, detail=f"unsupported {kind} extension: {filename}")
        return filename

    async def read_class_example_upload(upload: UploadFile) -> tuple[str, bytes]:
        filename = safe_upload_name(upload, set(CLASS_EXAMPLE_EXTENSIONS), "class example")
        extension = Path(filename).suffix.lower()
        chunks: list[bytes] = []
        total = 0
        try:
            while chunk := await upload.read(256 * 1024):
                total += len(chunk)
                if total > CLASS_EXAMPLE_MAX_BYTES:
                    raise HTTPException(status_code=413, detail=f"{filename}：示例图片超过 5 MB 上限")
                chunks.append(chunk)
        finally:
            await upload.close()
        content = b"".join(chunks)
        reason = image_validation_error(filename, content)
        if reason:
            raise HTTPException(status_code=422, detail=f"{filename}：{reason}")
        return extension, content

    def require_path_within(candidate: Path, parent: Path, detail: str) -> Path:
        resolved = candidate.expanduser().resolve()
        try:
            resolved.relative_to(parent.resolve())
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=detail) from exc
        return resolved

    def resolve_task_config(task_id: str) -> TaskConfig | None:
        preferred = task_configs / f"{task_id}.yaml"
        candidates = [preferred] if preferred.is_file() else []
        candidates.extend(path for path in task_configs.glob("*.yaml") if path != preferred)
        for path in candidates:
            try:
                config = load_task_config(path)
            except (OSError, ValueError, yaml.YAMLError):
                logging.getLogger(__name__).warning("Could not load task config %s", path, exc_info=True)
                continue
            if config.task_id == task_id:
                return config

        with session_scope(registry) as session:
            task = session.get(Task, task_id)
            if task is None:
                return None
            classes, display_names = decode_task_classes(task.classes_json)
            return TaskConfig(
                task_id=task.id,
                display_name=task.display_name,
                task_type=task.task_type,
                classes=classes,
                class_display_names=display_names,
                annotation_format=task.annotation_format,
            )

    def managed_uploaded_weight_directories(session, training_records: list[TrainingRunRecord]) -> list[Path]:
        upload_root = (root / "model-weights" / "uploads").resolve()
        deleting_ids = {record.id for record in training_records}
        candidates: set[Path] = set()
        for record in training_records:
            weight_path = Path(record.base_model).resolve()
            try:
                weight_path.relative_to(upload_root)
            except ValueError:
                continue
            candidates.add(weight_path.parent)
        if not candidates:
            return []

        retained_records = list(session.scalars(
            select(TrainingRunRecord).where(TrainingRunRecord.id.not_in(deleting_ids))
        )) if deleting_ids else list(session.scalars(select(TrainingRunRecord)))
        retained_directories = {Path(record.base_model).resolve().parent for record in retained_records}
        return sorted(candidates - retained_directories)

    def delete_downstream_records(session, model_ids: list[str], *, delete_artifacts: bool) -> list[Path]:
        if not model_ids:
            return []
        inference_records = list(session.scalars(select(InferenceRunRecord).where(InferenceRunRecord.model_version_id.in_(model_ids))))
        active_inference = next((record.id for record in inference_records if record.status in {"queued", "running"}), None)
        if active_inference is not None:
            raise HTTPException(status_code=409, detail=f"active inference run {active_inference} prevents cascade deletion")
        evaluation_records = list(session.scalars(select(EvaluationRunRecord).where(EvaluationRunRecord.model_version_id.in_(model_ids))))
        active_evaluation = next((record.id for record in evaluation_records if record.status in {"queued", "running"}), None)
        if active_evaluation is not None:
            raise HTTPException(status_code=409, detail=f"active evaluation run {active_evaluation} prevents cascade deletion")
        artifact_paths: list[Path] = []
        if delete_artifacts:
            for record in inference_records:
                if record.output_directory:
                    artifact_paths.append(Path(record.output_directory).resolve())
            for record in evaluation_records:
                if record.output_directory:
                    artifact_paths.append(Path(record.output_directory).resolve())
            for model in session.scalars(select(ModelVersionRecord).where(ModelVersionRecord.id.in_(model_ids))):
                config = json.loads(model.config_json)
                shared_pt = config.get("pt_path", "")
                if shared_pt:
                    validate_artifact_paths([Path(shared_pt).resolve()])
                candidates = [
                    item.get("path", "")
                    for name, item in config.get("artifacts", {}).items()
                    if name != "pt"
                ]
                artifact_paths.extend(Path(value).resolve() for value in candidates if value)
            validate_artifact_paths(artifact_paths)
        session.execute(delete(EvaluationRunRecord).where(EvaluationRunRecord.model_version_id.in_(model_ids)))
        session.execute(delete(InferenceRunRecord).where(InferenceRunRecord.model_version_id.in_(model_ids)))
        session.execute(delete(ModelVersionRecord).where(ModelVersionRecord.id.in_(model_ids)))
        return artifact_paths

    def validate_artifact_paths(paths: list[Path]) -> None:
        storage_root = root.resolve()
        for path in paths:
            try:
                path.relative_to(storage_root)
            except ValueError as exc:
                raise HTTPException(status_code=409, detail="cascade artifacts are outside storage root") from exc

    def remove_artifact_paths(paths: list[Path]) -> None:
        for path in sorted(set(paths), key=lambda item: len(item.parts), reverse=True):
            if path.is_dir():
                shutil.rmtree(path)
            elif path.is_file():
                path.unlink()
    backup_retention = int(os.environ.get("DATABASE_BACKUP_RETENTION", "10"))
    if not 1 <= backup_retention <= 100:
        raise ValueError("DATABASE_BACKUP_RETENTION must be between 1 and 100")
    app.state.database_backup_service = database_backup_service or DatabaseBackupService(
        registry,
        root / "registry" / "factory.db",
        root / "registry" / "backups",
        retention=backup_retention,
    )

    def active_operational_work() -> dict[str, int | str | None]:
        active_statuses = {"queued", "running", "evaluating", "exporting", "verifying"}
        return {
            "training": sum(run.status in active_statuses for run in training_repository.list()),
            "inference": sum(run["status"] in {"queued", "running"} for run in inference_repository.list()),
            "evaluation": sum(run["status"] in {"queued", "running"} for run in evaluation_repository.list()),
            "background_jobs": sum(job.status in {"pending", "running"} for job in job_tracker.list_jobs()),
            "heavy_operation": heavy_operation_guard.active_operation,
        }

    app.state.operational_health_collector = operational_health_collector or OperationalHealthCollector(
        storage_root=root,
        registry=registry,
        active_work=active_operational_work,
    )

    def heavy_operation(name: str, *, lane: str = "compute"):
        def decorate(function):
            @wraps(function)
            def guarded(*args, **kwargs):
                try:
                    with heavy_operation_guard.acquire(name, lane=lane):
                        return function(*args, **kwargs)
                except ActiveHeavyOperationError as exc:
                    raise HTTPException(status_code=409, detail=str(exc)) from exc
            return guarded
        return decorate

    def require_compute_idle() -> None:
        """Reject early when a long job already owns the compute lane.

        Training, inference and batch prelabel hold the lane for the whole
        subprocess lifetime, so this also reports a run that is already
        training rather than only the request that spawned it.
        """
        if (active := heavy_operation_guard.active_operation) is not None:
            raise HTTPException(status_code=409, detail=f"heavy operation already active: {active}")

    def start_training_child(run, **kwargs):
        """Start a queued run; a lost lane race must not leave a stuck record."""
        try:
            return training_executor.start(run.id, **kwargs)
        except ActiveTrainingRunError as exc:
            _discard_queued_run(run.id, "another training run is active")
            raise HTTPException(status_code=409, detail="another training run is active") from exc
        except ActiveHeavyOperationError as exc:
            _discard_queued_run(run.id, str(exc))
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    def _discard_queued_run(run_id: str, reason: str) -> None:
        try:
            training_repository.transition(run_id, "cancelled", message=reason)
        except (InvalidTrainingTransition, KeyError):
            pass
    # Forwarding headers are only honoured from these proxies; see client_ip().
    app.state.trusted_proxy_networks = trusted_proxy_networks_from_environment(
        os.environ
    )
    if authentication_enabled:
        app.add_middleware(EarlyAuthMiddleware, service=auth_service)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_allowed_origins(),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(
        AuthSecurityMiddleware,
        trusted_origins=trusted_origins_from_environment(os.environ),
    )

    @app.get("/api/health", response_model=SystemStatusResponse)
    def health() -> SystemStatusResponse:
        return SystemStatusResponse(**system_status(registry, root, database_path))

    @app.get("/api/health/details")
    def detailed_health() -> dict:
        return app.state.operational_health_collector.collect()

    def database_backup_response(backup: DatabaseBackup) -> DatabaseBackupResponse:
        return DatabaseBackupResponse(
            id=backup.id,
            relative_path=backup.path.relative_to(root).as_posix(),
            size_bytes=backup.size_bytes,
            sha256=backup.sha256,
            integrity_check=backup.integrity_check,
            created_at=backup.created_at,
        )

    @app.post(
        "/api/operations/database-backups",
        response_model=DatabaseBackupResponse,
        status_code=201,
        dependencies=[Depends(require_operator)],
    )
    @heavy_operation("database-backup", lane=LANE_IO)
    def create_database_backup() -> DatabaseBackupResponse:
        return database_backup_response(app.state.database_backup_service.create())

    @app.get(
        "/api/operations/database-backups",
        response_model=list[DatabaseBackupResponse],
    )
    def list_database_backups() -> list[DatabaseBackupResponse]:
        return [
            database_backup_response(backup)
            for backup in app.state.database_backup_service.list()
        ]

    @app.post("/api/training-resources/cleanup", dependencies=[Depends(require_operator)])
    @heavy_operation("training-resource-cleanup", lane=LANE_IO)
    def cleanup_training_resource_cache() -> dict:
        active_statuses = {"queued", "running", "evaluating", "exporting", "verifying"}
        active_run = next(
            (run for run in training_repository.list() if run.status in active_statuses),
            None,
        )
        if active_run is not None:
            raise HTTPException(
                status_code=409,
                detail=f"training run {active_run.id} is active; wait or cancel it before cleanup",
            )
        active_inference = next(
            (run for run in inference_repository.list() if run["status"] in {"queued", "running"}),
            None,
        )
        if active_inference is not None:
            raise HTTPException(
                status_code=409,
                detail=f"inference run {active_inference['id']} is active; wait or cancel it before cleanup",
            )
        return training_resource_cleanup(root).model_dump()

    @app.get("/api/dashboard", response_model=DashboardSummary)
    def dashboard() -> DashboardSummary:
        return dashboard_summary(registry)

    @app.get("/api/workspace-overview")
    def workspace_overview(
        request: Request,
        collection_limit: int = Query(default=50, ge=1, le=500),
        release_limit: int = Query(default=50, ge=1, le=500),
        run_limit: int = Query(default=50, ge=1, le=500),
        model_limit: int = Query(default=100, ge=1, le=500),
        inference_limit: int = Query(default=50, ge=1, le=500),
    ) -> dict:
        """Everything the workbench shell and dashboard need, in one round trip.

        The home page used to fire nine requests (dashboard, tasks, collections,
        releases, health, training runs, model versions, inference runs, and the
        dashboard again from the platform repository). On a link with ~70 ms
        round trips that alone costs most of a second, so the shell now asks for
        one payload and every list is bounded.
        """
        summary = dashboard_summary(registry)
        tasks = list_tasks(registry)
        collections = list_video_collections(registry, limit=collection_limit)
        releases = list_dataset_releases(registry, root, limit=release_limit)
        training_runs = training_repository.list(limit=run_limit)
        models = model_repository.list(limit=model_limit)
        inference_runs = inference_repository.list(limit=inference_limit)
        with session_scope(registry) as session:
            totals = {
                "collections": int(
                    session.scalar(select(func.count()).select_from(VideoCollection)) or 0
                ),
                "releases": int(
                    session.scalar(select(func.count()).select_from(DatasetRelease)) or 0
                ),
                "training_runs": int(
                    session.scalar(select(func.count()).select_from(TrainingRunRecord)) or 0
                ),
                "models": int(
                    session.scalar(select(func.count()).select_from(ModelVersionRecord)) or 0
                ),
                "inference_runs": int(
                    session.scalar(select(func.count()).select_from(InferenceRunRecord).where(InferenceRunRecord.archived_at.is_(None))) or 0
                ),
            }
        return {
            "summary": summary.model_dump(mode="json"),
            "tasks": [task.model_dump(mode="json") for task in tasks],
            "collections": {
                "items": [item.model_dump(mode="json") for item in collections],
                "total": totals["collections"],
                "limit": collection_limit,
            },
            "releases": {
                "items": [item.model_dump(mode="json") for item in releases],
                "total": totals["releases"],
                "limit": release_limit,
            },
            "training_runs": {
                "items": [_training_response(run).model_dump(mode="json") for run in training_runs],
                "total": totals["training_runs"],
                "limit": run_limit,
            },
            "models": {
                "items": [_model_response(model).model_dump(mode="json") for model in models],
                "total": totals["models"],
                "limit": model_limit,
            },
            "inference_runs": {
                "items": [
                    _inference_response(run, include_result=False).model_dump(mode="json")
                    for run in inference_runs
                ],
                "total": totals["inference_runs"],
                "limit": inference_limit,
            },
            "feedback": feedback_service.overview_feedback(
                registry, resolve_actor(app, request)
            ),
            "health": system_status(registry, root, database_path),
        }

    def fill_task_display_names(tasks: list[TaskSummary]) -> None:
        for task in tasks:
            if all(name in task.class_display_names for name in task.classes):
                continue
            config = resolve_task_config(task.id)
            if config is not None:
                for name in task.classes:
                    if name not in task.class_display_names and name in config.class_display_names:
                        task.class_display_names[name] = config.class_display_names[name]

    @app.get("/api/tasks", response_model=list[TaskSummary])
    def tasks() -> list[TaskSummary]:
        result = list_tasks(registry)
        fill_task_display_names(result)
        return result

    @app.get("/api/tasks/overview", response_model=list[TaskOverview])
    def tasks_overview() -> list[TaskOverview]:
        result = task_overviews(registry)
        fill_task_display_names(result)
        return result

    @app.post("/api/tasks", response_model=TaskSummary, status_code=201)
    def create_task(req: TaskCreateRequest) -> TaskSummary:
        config_path = task_configs / f"{req.id}.yaml"
        with session_scope(registry) as session:
            if session.get(Task, req.id) is not None or config_path.exists():
                raise HTTPException(status_code=409, detail="task id already exists")
            annotation_format = "yolo-detect" if req.task_type == "detect" else "yolo-seg"
            task_configs.mkdir(parents=True, exist_ok=True)
            temporary_path = config_path.with_suffix(".yaml.tmp")
            temporary_path.write_text(yaml.safe_dump({
                "task_id": req.id,
                "display_name": req.display_name,
                "task_type": req.task_type,
                "classes": req.classes,
                "class_display_names": req.class_display_names,
                "annotation_format": annotation_format,
            }, allow_unicode=True, sort_keys=False), encoding="utf-8")
            temporary_path.replace(config_path)
            task = Task(id=req.id, display_name=req.display_name, task_type=req.task_type, annotation_format=annotation_format, classes_json=encode_task_classes(req.classes, req.class_display_names))
            session.add(task)
            session.flush()
            session.refresh(task)
            return TaskSummary(id=task.id, display_name=task.display_name, task_type=task.task_type, annotation_format=task.annotation_format, classes=req.classes, class_display_names=req.class_display_names, created_at=task.created_at)

    @app.patch("/api/tasks/{task_id}", response_model=TaskSummary)
    def update_task(task_id: str, req: TaskUpdateRequest, request: Request) -> TaskSummary:
        from yolo_factory.frames.selection import batch_lock
        with batch_lock(root, f'task:{task_id}'):
            return update_task_locked(task_id, req, request)

    def update_task_locked(task_id: str, req: TaskUpdateRequest, request: Request) -> TaskSummary:
        config_path = task_configs / f"{task_id}.yaml"
        old_config = None
        config_written = False
        type_change = None
        try:
            with session_scope(registry) as session:
                # Serialize the safety check with shape/release creation on SQLite.
                session.execute(text("BEGIN IMMEDIATE"))
                old_config = config_path.read_bytes() if config_path.is_file() else None
                task = session.get(Task, task_id)
                if task is None:
                    raise HTTPException(status_code=404, detail="task not found")
                if req.task_type == task.task_type and req.display_name is None and req.class_display_names is None and not req.append_classes:
                    classes, display_names = decode_task_classes(task.classes_json)
                    return TaskSummary(id=task.id, display_name=task.display_name, task_type=task.task_type,
                        annotation_format=task.annotation_format, classes=classes, class_display_names=display_names, created_at=task.created_at)
                if req.task_type is not None and req.task_type != task.task_type:
                    shape = session.scalar(select(AnnotationShapeRecord.id).join(AnnotationImageRecord, AnnotationShapeRecord.frame_id == AnnotationImageRecord.frame_id).where(AnnotationImageRecord.task_id == task_id).limit(1))
                    if shape:
                        raise HTTPException(status_code=409, detail="该任务已有标注形状，不能直接切换任务类型")
                    if session.scalar(select(TaskClassExample.id).where(TaskClassExample.task_id == task_id).limit(1)):
                        raise HTTPException(status_code=409, detail="该任务已有类别示例图，请先删除示例图再切换任务类型")
                    if session.scalar(select(DatasetRelease.id).where(DatasetRelease.task_id == task_id).limit(1)):
                        raise HTTPException(status_code=409, detail="该任务已有数据集版本，不能直接切换任务类型")
                    if session.scalar(select(AnnotationExport.id).where(AnnotationExport.task_id == task_id).limit(1)):
                        raise HTTPException(status_code=409, detail="该任务已有标注导出记录，不能直接切换任务类型")
                    if session.scalar(select(TrainingRunRecord.id).join(DatasetRelease, TrainingRunRecord.dataset_release_id == DatasetRelease.id).where(DatasetRelease.task_id == task_id).limit(1)):
                        raise HTTPException(status_code=409, detail="该任务已有训练记录，不能直接切换任务类型")
                    if session.scalar(select(ModelVersionRecord.id).join(DatasetRelease, ModelVersionRecord.dataset_release_id == DatasetRelease.id).where(DatasetRelease.task_id == task_id).limit(1)):
                        raise HTTPException(status_code=409, detail="该任务已有模型版本，不能直接切换任务类型")
                    # Background jobs do not reliably record their task id. Be
                    # conservative until every writer has finished.
                    active_job = session.scalar(select(BackgroundJobRecord.id).where(BackgroundJobRecord.status.in_(("pending", "queued", "running"))).limit(1))
                    active_prelabel = session.scalar(select(PrelabelRunRecord.id).where(PrelabelRunRecord.task_id == task_id, PrelabelRunRecord.status.in_(("pending", "queued", "running"))).limit(1))
                    if active_job or active_prelabel:
                        raise HTTPException(status_code=409, detail="有后台任务正在运行或排队，请等待标注、抽帧等任务完成后再切换")
                    type_change = (task.task_type, req.task_type)
                    task.task_type = req.task_type
                    task.annotation_format = "yolo-detect" if req.task_type == "detect" else "yolo-seg"
                classes, current_display_names = decode_task_classes(task.classes_json)
                if old_config is not None:
                    try:
                        existing_config = yaml.safe_load(old_config.decode("utf-8")) or {}
                    except (UnicodeError, yaml.YAMLError) as exc:
                        raise HTTPException(status_code=409, detail="任务配置文件无法读取，请先修复配置") from exc
                    if not isinstance(existing_config, dict):
                        raise HTTPException(status_code=409, detail="任务配置文件格式不正确")
                    configured_names = existing_config.get("class_display_names") or {}
                    if isinstance(configured_names, dict):
                        for name in classes:
                            if name not in current_display_names and isinstance(configured_names.get(name), str):
                                current_display_names[name] = configured_names[name]
                else:
                    existing_config = {}
                    # Older installations may use a differently named YAML;
                    # honor the same lookup used by task listing before creating
                    # the preferred <task_id>.yaml override.
                    fallback_config = resolve_task_config(task_id)
                    if fallback_config is not None:
                        for name in classes:
                            if name not in current_display_names and name in fallback_config.class_display_names:
                                current_display_names[name] = fallback_config.class_display_names[name]
                additions = []
                seen = {name.casefold() for name in classes}
                for item in req.append_classes:
                    name = item.name.strip()
                    if not name or name.casefold() in seen:
                        raise HTTPException(status_code=422, detail="class names must be non-blank and unique")
                    seen.add(name.casefold())
                    additions.append((name, (item.display_name or "").strip()))
                display_names = dict(req.class_display_names) if req.class_display_names is not None else current_display_names
                unknown = set(display_names) - set(classes)
                if unknown:
                    raise HTTPException(status_code=422, detail="class display names must target declared classes")
                for name, display_name in additions:
                    classes.append(name)
                    if display_name:
                        display_names[name] = display_name
                task.classes_json = encode_task_classes(classes, display_names)
                if req.display_name is not None:
                    task.display_name = req.display_name or None
                existing_config.update({"task_id": task.id, "display_name": task.display_name, "task_type": task.task_type,
                    "classes": classes, "class_display_names": display_names, "annotation_format": task.annotation_format})
                task_configs.mkdir(parents=True, exist_ok=True)
                temporary_path = config_path.with_name(f".{config_path.name}.{uuid.uuid4().hex}.tmp")
                try:
                    temporary_path.write_text(yaml.safe_dump(existing_config, allow_unicode=True, sort_keys=False), encoding="utf-8")
                    temporary_path.replace(config_path)
                    config_written = True
                finally:
                    temporary_path.unlink(missing_ok=True)
                session.flush()
                result = TaskSummary(id=task.id, display_name=task.display_name, task_type=task.task_type,
                    annotation_format=task.annotation_format, classes=classes, class_display_names=display_names, created_at=task.created_at)
        except Exception:
            if config_written:
                if old_config is None:
                    config_path.unlink(missing_ok=True)
                else:
                    temporary_path = config_path.with_name(f".{config_path.name}.{uuid.uuid4().hex}.restore")
                    try:
                        temporary_path.write_bytes(old_config)
                        temporary_path.replace(config_path)
                    finally:
                        temporary_path.unlink(missing_ok=True)
            raise
        if type_change:
            request.state.task_type_change = type_change
        return result

    @app.get("/api/tasks/{task_id}/class-examples", response_model=list[TaskClassExampleResponse])
    def list_class_examples(task_id: str) -> list[TaskClassExampleResponse]:
        try:
            examples = class_examples.list(task_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="task not found") from exc
        return [_class_example_response(example) for example in examples]

    @app.post(
        "/api/tasks/{task_id}/class-examples",
        response_model=TaskClassExampleResponse,
        status_code=201,
        dependencies=[Depends(require_operator)],
    )
    async def create_class_example(
        task_id: str,
        file: UploadFile = File(...),
        class_key: str = Form(...),
        shapes_json: str = Form(...),
        caption: str | None = Form(None),
    ) -> TaskClassExampleResponse:
        extension, content = await read_class_example_upload(file)
        try:
            example = class_examples.create(
                task_id,
                class_key=class_key,
                caption=caption,
                shapes_json=shapes_json,
                extension=extension,
                content=content,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="task not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _class_example_response(example)

    def dataset_example_error(error: ValueError) -> str:
        detail = str(error)
        if any('\u4e00' <= ch <= '\u9fff' for ch in detail):
            return detail
        if 'at most 3 example' in detail:
            return '每个类别最多保存 3 张示例图'
        if 'class_key' in detail:
            return '所选类别不属于当前任务'
        if 'caption' in detail:
            return '示例说明不能超过 200 字'
        if 'outline' in detail or 'shapes_json' in detail or 'box' in detail or 'polygon' in detail:
            return '轮廓无效，请重新绘制符合当前任务类型的轮廓'
        return '示例图校验失败，请检查图片和填写内容'

    @app.post('/api/tasks/{task_id}/class-examples/from-annotation', response_model=TaskClassExampleResponse, status_code=201, dependencies=[Depends(require_operator)])
    def create_class_example_from_annotation(task_id: str, req: TaskClassExampleFromAnnotationRequest) -> TaskClassExampleResponse:
        try:
            example = class_examples.create_from_annotation(task_id, frame_id=req.frame_id, class_key=req.class_key,
                shape_ids=req.shape_ids, caption=req.caption)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail='任务不存在') from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=dataset_example_error(exc)) from exc
        except OSError as exc:
            raise HTTPException(status_code=409, detail='保存示例图失败，请检查存储空间后重试') from exc
        return _class_example_response(example)

    @app.post('/api/tasks/{task_id}/class-examples/from-dataset', response_model=TaskClassExampleResponse, status_code=201, dependencies=[Depends(require_operator)])
    def create_class_example_from_dataset(task_id: str, req: TaskClassExampleFromDatasetRequest) -> TaskClassExampleResponse:
        try:
            if not (req.caption or '').strip():
                raise ValueError('请填写示例图说明')
            extension, content = class_examples.dataset_image(task_id, req.release_id, req.image_path)
            shapes = json.dumps(req.shapes_json, ensure_ascii=False) if isinstance(req.shapes_json, list) else req.shapes_json
            example = class_examples.create(task_id, class_key=req.class_key, caption=req.caption,
                shapes_json=shapes, extension=extension, content=content)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail='任务或数据集版本不存在') from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=dataset_example_error(exc)) from exc
        return _class_example_response(example)

    @app.patch('/api/tasks/{task_id}/class-examples/{example_id}/from-dataset', response_model=TaskClassExampleResponse, dependencies=[Depends(require_operator)])
    def update_class_example_from_dataset(task_id: str, example_id: str, req: TaskClassExampleReplaceFromDatasetRequest) -> TaskClassExampleResponse:
        try:
            extension, content = class_examples.dataset_image(task_id, req.release_id, req.image_path)
            shapes = json.dumps(req.shapes_json, ensure_ascii=False) if isinstance(req.shapes_json, list) else req.shapes_json
            example = class_examples.replace_from_dataset(task_id, example_id, extension=extension, content=content,
                shapes_json=shapes, caption=req.caption, sort_order=req.sort_order)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail='任务、示例图或数据集版本不存在') from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=dataset_example_error(exc)) from exc
        return _class_example_response(example)

    @app.patch(
        "/api/tasks/{task_id}/class-examples/{example_id}",
        response_model=TaskClassExampleResponse,
        dependencies=[Depends(require_operator)],
    )
    async def update_class_example(
        task_id: str,
        example_id: str,
        shapes_json: str | None = Form(None),
        caption: str | None = Form(None),
        sort_order: int | None = Form(None),
        file: UploadFile | None = File(None),
    ) -> TaskClassExampleResponse:
        extension: str | None = None
        content: bytes | None = None
        if file is not None:
            extension, content = await read_class_example_upload(file)
        try:
            example = class_examples.update(
                task_id,
                example_id,
                caption=caption,
                shapes_json=shapes_json,
                sort_order=sort_order,
                extension=extension,
                content=content,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="class example not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _class_example_response(example)

    @app.delete(
        "/api/tasks/{task_id}/class-examples/{example_id}",
        status_code=204,
        dependencies=[Depends(require_operator)],
    )
    def delete_class_example(task_id: str, example_id: str) -> Response:
        try:
            class_examples.delete(task_id, example_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="class example not found") from exc
        return Response(status_code=204)

    @app.get("/api/task-class-examples/{example_id}/image")
    def class_example_image(example_id: str) -> FileResponse:
        try:
            example = class_examples.get(example_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="class example not found") from exc
        path = class_examples.media_path(example, "image")
        if not path.is_file():
            raise HTTPException(status_code=404, detail="class example image not found")
        return FileResponse(path, media_type=_CLASS_EXAMPLE_MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream"))

    @app.get("/api/task-class-examples/{example_id}/thumbnail")
    def class_example_thumbnail(example_id: str) -> FileResponse:
        try:
            example = class_examples.get(example_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="class example not found") from exc
        thumb = class_examples.media_path(example, "thumbnail")
        if thumb.is_file():
            return FileResponse(thumb, media_type="image/jpeg")
        source = class_examples.media_path(example, "image")
        if not source.is_file():
            raise HTTPException(status_code=404, detail="class example image not found")
        return _thumbnail_response(root, source, example.id, cache_group="task-class-examples", size=CLASS_EXAMPLE_THUMBNAIL_SIZE)

    @app.delete("/api/tasks/{task_id}", status_code=204, dependencies=[Depends(require_operator)])
    def delete_task(task_id: str, delete_artifacts: bool = False, cascade: bool = False) -> Response:
        artifact_paths: list[Path] = []
        config_path = task_configs / f"{task_id}.yaml"
        with session_scope(registry) as session:
            task = session.get(Task, task_id)
            if task is None:
                raise HTTPException(status_code=404, detail="task not found")

            collection_ids = list(session.scalars(select(VideoCollection.id).where(VideoCollection.task_id == task_id)))
            annotation_frame_ids = list(session.scalars(select(AnnotationImageRecord.frame_id).where(AnnotationImageRecord.task_id == task_id)))
            export_ids = list(session.scalars(select(AnnotationExport.id).where(AnnotationExport.task_id == task_id)))
            release_ids = list(session.scalars(select(DatasetRelease.id).where(DatasetRelease.task_id == task_id)))
            dependencies = collection_ids or annotation_frame_ids or export_ids or release_ids
            if dependencies and not cascade:
                raise HTTPException(status_code=409, detail=f"task is referenced by resource {dependencies[0]}; use cascade deletion")

            if cascade:
                collections = list(session.scalars(select(VideoCollection).where(VideoCollection.task_id == task_id)))
                batches = list(session.scalars(select(FrameBatch).where(FrameBatch.collection_id.in_(collection_ids)))) if collection_ids else []
                batch_ids = [batch.id for batch in batches]
                video_assets = list(session.scalars(select(VideoAsset).where(VideoAsset.collection_id.in_(collection_ids)))) if collection_ids else []
                frame_ids = list(session.scalars(select(FrameAsset.id).where(FrameAsset.batch_id.in_(batch_ids)))) if batch_ids else []
                exports = list(session.scalars(select(AnnotationExport).where(AnnotationExport.task_id == task_id)))
                releases = list(session.scalars(select(DatasetRelease).where(DatasetRelease.task_id == task_id)))
                training_records = list(session.scalars(select(TrainingRunRecord).where(TrainingRunRecord.dataset_release_id.in_(release_ids)))) if release_ids else []
                active_training = next((record.id for record in training_records if record.status in {"queued", "running", "evaluating", "exporting", "verifying"}), None)
                if active_training is not None:
                    raise HTTPException(status_code=409, detail=f"active training run {active_training} prevents cascade deletion")
                training_ids = [record.id for record in training_records]
                model_ids = list(session.scalars(select(ModelVersionRecord.id).where(ModelVersionRecord.dataset_release_id.in_(release_ids)))) if release_ids else []

                if delete_artifacts:
                    artifact_paths.extend((root / asset.stored_path).resolve() for asset in video_assets)
                    artifact_paths.extend((root / batch.manifest_path).resolve().parent for batch in batches)
                    artifact_paths.extend((root / export.zip_path).resolve() for export in exports)
                    artifact_paths.extend((root / release.release_path).resolve() for release in releases)
                    artifact_paths.extend(Path(record.run_directory).resolve() for record in training_records if record.run_directory)
                    artifact_paths.extend(managed_uploaded_weight_directories(session, training_records))
                    validate_artifact_paths(artifact_paths)

                artifact_paths.extend(delete_downstream_records(session, model_ids, delete_artifacts=delete_artifacts))
                if training_ids:
                    session.execute(delete(TrainingRunRecord).where(TrainingRunRecord.id.in_(training_ids)))
                if release_ids:
                    session.execute(delete(DatasetRelease).where(DatasetRelease.id.in_(release_ids)))
                if export_ids:
                    session.execute(delete(AnnotationExport).where(AnnotationExport.id.in_(export_ids)))
                all_annotation_frame_ids = list(dict.fromkeys([*annotation_frame_ids, *frame_ids]))
                if all_annotation_frame_ids:
                    session.execute(delete(AnnotationShapeRecord).where(AnnotationShapeRecord.frame_id.in_(all_annotation_frame_ids)))
                    session.execute(delete(AnnotationImageRecord).where(AnnotationImageRecord.frame_id.in_(all_annotation_frame_ids)))
                if frame_ids:
                    session.execute(delete(FrameAsset).where(FrameAsset.id.in_(frame_ids)))
                if batch_ids:
                    session.execute(delete(FrameBatch).where(FrameBatch.id.in_(batch_ids)))
                if collection_ids:
                    session.execute(delete(VideoAsset).where(VideoAsset.collection_id.in_(collection_ids)))
                    session.execute(delete(VideoCollection).where(VideoCollection.id.in_(collection_ids)))

            # Class examples are task metadata, not downstream data: removing
            # them must never block a safe delete, so always clean them up.
            artifact_paths.extend(class_examples.remove_for_task(session, task_id))
            session.delete(task)

        validate_artifact_paths(artifact_paths)
        remove_artifact_paths(artifact_paths)
        if config_path.is_file():
            config_path.unlink()
        return Response(status_code=204)

    @app.get(
        "/api/video-collections",
        response_model=list[VideoCollectionSummary],
    )
    def video_collections(
        limit: int | None = Query(default=None, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> list[VideoCollectionSummary]:
        return list_video_collections(registry, limit=limit, offset=offset)

    @app.get("/api/video-collections/overview/page", response_model=VideoCollectionOverviewPage)
    def video_collection_overview_page(
        page: int = Query(1, ge=1), page_size: int = Query(12, ge=1, le=100),
        q: str | None = None, task_id: str | None = None,
        stage: Literal["empty", "need-extract", "need-screen", "ready", "annotating", "done", "all-rejected"] | None = None,
        sort: Literal["recent_activity", "recent_created"] = "recent_activity",
    ):
        return video_collection_overviews_page(registry, page, page_size, q, task_id, stage, sort)

    @app.get(
        "/api/video-collections/overview",
        response_model=list[VideoCollectionOverview],
    )
    def video_collection_overview() -> list[VideoCollectionOverview]:
        return video_collection_overviews(registry)

    @app.get(
        "/api/video-collections/{collection_id}/contents",
        response_model=VideoCollectionContents,
    )
    def video_collection_contents_route(
        collection_id: str,
        asset_page: int = Query(1, ge=1),
        asset_page_size: int = Query(24, ge=1, le=120),
    ) -> VideoCollectionContents:
        contents = video_collection_contents(
            registry,
            collection_id,
            asset_page=asset_page,
            asset_page_size=asset_page_size,
        )
        if contents is None:
            raise HTTPException(status_code=404, detail="video collection not found")
        return contents

    @app.get(
        "/api/dataset-releases",
        response_model=list[DatasetReleaseSummary],
    )
    def dataset_releases(
        limit: int | None = Query(default=None, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> list[DatasetReleaseSummary]:
        return list_dataset_releases(registry, root, limit=limit, offset=offset)

    @app.get(
        "/api/dataset-releases/reconciliation",
        response_model=list[DatasetReconciliationFindingResponse],
    )
    def dataset_release_reconciliation() -> list[DatasetReconciliationFindingResponse]:
        return [DatasetReconciliationFindingResponse(**finding.to_dict()) for finding in scan_dataset_releases(registry, root)]

    @app.post(
        "/api/dataset-releases/reconciliation/register",
        response_model=DatasetReleaseSummary,
        status_code=201,
    )
    def register_reconciled_dataset_release(req: DatasetReconciliationRegisterRequest) -> DatasetReleaseSummary:
        try:
            release = register_orphan_release(registry, root, req.release_path)
        except DatasetReconciliationError as exc:
            detail = str(exc)
            status_code = 422 if "outside" in detail or "symbolic" in detail else 409
            raise HTTPException(status_code=status_code, detail=detail) from exc
        return next(item for item in list_dataset_releases(registry, root) if item.id == release.id)

    @app.get("/api/dataset-releases/compare")
    def compare_dataset_release_versions(
        base_id: str = Query(min_length=1, max_length=200),
        target_id: str = Query(min_length=1, max_length=200),
    ) -> dict:
        try:
            return compare_dataset_releases(registry, root, base_id=base_id, target_id=target_id)
        except DatasetReleaseComparisonError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    @app.get("/api/dataset-releases/{release_id}/quality")
    def dataset_release_quality(release_id: str) -> dict:
        with session_scope(registry) as session:
            release = session.get(DatasetRelease, release_id)
            if release is None or release.status != "published":
                raise HTTPException(status_code=404, detail="published dataset release not found")
            task = session.get(Task, release.task_id)
            if task is None:
                raise HTTPException(status_code=409, detail="dataset task is missing")
            class_names, _ = decode_task_classes(task.classes_json)
            release_path = (root / release.release_path).resolve()
        return analyze_dataset_quality(release_path, class_names=class_names).model_dump()

    @app.get("/api/dataset-releases/{release_id}/class-coverage")
    def dataset_release_class_coverage(release_id: str) -> dict:
        with session_scope(registry) as session:
            release = session.get(DatasetRelease, release_id)
            if release is None or release.status != "published":
                raise HTTPException(status_code=404, detail="published dataset release not found")
            release_path = (root / release.release_path).resolve()
        try:
            return {"release_id": release_id, **class_coverage(release_path)}
        except (OSError, ValueError, yaml.YAMLError) as exc:
            raise HTTPException(status_code=409, detail=f"无法读取数据集覆盖统计：{exc}") from exc

    def weight_candidates(release_id: str) -> list[dict]:
        with session_scope(registry) as session:
            release = session.get(DatasetRelease, release_id)
            if release is None or release.status != "published":
                raise HTTPException(status_code=404, detail="published dataset release not found")
            task_id = release.task_id
            task_releases = {r.id for r in session.scalars(select(DatasetRelease).where(DatasetRelease.task_id == task_id))}
        candidates = []
        managed = (root / "training-runs").resolve()
        def add(source, identifier, label, dataset_id, path, created, finished, classes, metrics, status):
            if not path or dataset_id not in task_releases:
                return
            try:
                resolved = Path(path).resolve()
                if not resolved.is_relative_to(managed) or not resolved.is_file() or resolved.suffix.lower() != ".pt":
                    return
                digest = sha256_file(resolved)
            except (OSError, ValueError):
                return
            candidates.append({"id": identifier, "source": source, "label": label, "task_id": task_id,
                "dataset_release_id": dataset_id, "path": str(resolved), "created_at": created,
                "finished_at": finished, "sha256": digest, "class_names": classes,
                "metrics": metrics, "status": status})
        for run in training_repository.list(status="completed"):
            classes = [run.spec.class_aliases.get(c, c) for c in run.spec.selected_classes] or None
            add("history_run", run.id, run.spec.name, run.spec.dataset_release_id,
                run.artifacts.get("best_pt"), run.created_at, run.finished_at, classes, run.metrics, run.status)
        for model in model_repository.list():
            if model.status not in {"published", "candidate"}:
                continue
            classes = [model.spec.class_aliases.get(c, c) for c in model.spec.selected_classes] or None
            add("model_version", model.id, f"{model.spec.name} v{model.spec.version}", model.spec.dataset_release_id,
                model.spec.pt_path, model.created_at, None, classes, model.spec.metrics, model.status)
        return candidates

    def mapping_for(source: str, ref: str | None, release_id: str, selected: list[str], aliases: dict[str, str], uploaded_classes: list[str] | None = None) -> tuple[dict, dict | None]:
        with session_scope(registry) as session:
            release = session.get(DatasetRelease, release_id)
            if release is None or release.status != "published":
                raise HTTPException(status_code=404, detail="published dataset release not found")
            task = session.get(Task, release.task_id)
            if task is None:
                raise HTTPException(status_code=409, detail="dataset task is missing")
            task_classes, _ = decode_task_classes(task.classes_json)
        selected = selected or task_classes
        if not selected or len(selected) != len(set(selected)) or any(c not in task_classes for c in selected):
            raise HTTPException(status_code=422, detail="selected classes must exist in the dataset task")
        if any(c not in selected for c in aliases):
            raise HTTPException(status_code=422, detail="class aliases must target selected classes")
        target = [aliases.get(c, "").strip() or c for c in selected]
        candidate = None
        if source in {"history_run", "model_version"}:
            if not ref:
                raise HTTPException(status_code=422, detail="请选择权重来源记录")
            candidate = next((c for c in weight_candidates(release_id) if c["source"] == source and c["id"] == ref), None)
            if candidate is None:
                raise HTTPException(status_code=409, detail="权重不存在、不可用或不属于当前任务")
        known = candidate["class_names"] if candidate else uploaded_classes if source == "upload" else None
        mapping = check_weight_mapping(known, target)
        mapping["training_classes"] = target
        if source == "official":
            mapping.update(status="compatible", requires_confirmation=False)
        elif mapping["requires_confirmation"]:
            mapping["status"] = "needs_confirmation"
        return mapping, candidate

    @app.get("/api/training-weight-candidates")
    def training_weight_candidates(dataset_release_id: str = Query(min_length=1, max_length=160)) -> list[dict]:
        return weight_candidates(dataset_release_id)

    @app.post("/api/training-weight-mapping/check")
    def training_weight_mapping_check(req: WeightMappingCheckRequest) -> dict:
        mapping, _ = mapping_for(req.base_weight_source, req.base_weight_ref, req.dataset_release_id, req.selected_classes, req.class_aliases)
        return mapping

    async def safe_inspect_weight(path: Path) -> list[str] | None:
        try:
            return await asyncio.to_thread(inspect_weight_classes, path)
        except Exception:
            logging.getLogger(__name__).warning("Weight class inspection failed", exc_info=True)
            return None

    @app.post("/api/training-weight-mapping/check-upload", dependencies=[Depends(require_operator)])
    async def training_weight_mapping_check_upload(
        file: UploadFile = File(...),
        dataset_release_id: str = Form(...),
        selected_classes: str = Form("[]"),
        class_aliases: str = Form("{}"),
    ) -> dict:
        filename = safe_upload_name(file, {".pt"}, "model weight")
        try:
            selected = json.loads(selected_classes)
            aliases = json.loads(class_aliases)
            if not isinstance(selected, list) or not all(isinstance(item, str) for item in selected) or not isinstance(aliases, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in aliases.items()):
                raise ValueError("invalid classes or aliases")
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=422, detail="selected_classes or class_aliases is invalid JSON") from exc
        with tempfile.TemporaryDirectory(prefix="trainforge-weight-check-") as directory:
            path = Path(directory) / filename
            if await save_uploaded_file(file, path) == 0:
                raise HTTPException(status_code=422, detail="model weight file is empty")
            classes = await safe_inspect_weight(path)
            mapping, _ = mapping_for("upload", None, dataset_release_id, selected, aliases, classes)
            return mapping

    def start_training_run(req: TrainingRunCreateRequest, uploaded_weight_classes: list[str] | None = None) -> TrainingRunResponse:
        require_compute_idle()
        if req.preset_id != "custom":
            try:
                preset = resolve_training_preset(req.preset_id, task_type=req.task_type, device=req.device)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            req = req.model_copy(update=preset.model_dump())
        if any(run.status in {"running", "evaluating", "exporting", "verifying"} for run in training_repository.list()):
            raise HTTPException(status_code=409, detail="another training run is active")
        if any(run["status"] in {"queued", "running"} for run in inference_repository.list()):
            raise HTTPException(status_code=409, detail="another GPU operation is active")
        with session_scope(registry) as session:
            release = session.get(DatasetRelease, req.dataset_release_id)
            if release is None or release.status != "published":
                raise HTTPException(status_code=404, detail="published dataset release not found")
            task = session.get(Task, release.task_id)
            if task is None:
                raise HTTPException(status_code=409, detail="dataset task is missing")
            if task.task_type != req.task_type:
                raise HTTPException(status_code=409, detail="training task does not match dataset release")
            task_classes, task_display_names = decode_task_classes(task.classes_json)
            selected_classes = req.selected_classes or task_classes
            if not selected_classes or any(class_name not in task_classes for class_name in selected_classes):
                raise HTTPException(status_code=409, detail="selected classes must exist in the dataset task")
            class_aliases = {name: alias.strip() for name, alias in req.class_aliases.items() if alias.strip()}
            if any(class_name not in selected_classes for class_name in class_aliases):
                raise HTTPException(status_code=409, detail="class aliases must target selected classes")
            release_path = (root / release.release_path).resolve()
            data_yaml_path = release_path / "data.yaml"
            if not data_yaml_path.is_file():
                raise HTTPException(status_code=409, detail="dataset release data.yaml is missing")
            quality_report = analyze_dataset_quality(release_path, class_names=task_classes)
            if quality_report.blockers:
                raise HTTPException(
                    status_code=409,
                    detail="dataset quality blockers: " + ", ".join(quality_report.blockers),
                )
            try:
                coverage = class_coverage(release_path)
            except (OSError, ValueError, yaml.YAMLError) as exc:
                raise HTTPException(status_code=409, detail=f"无法读取数据集覆盖统计：{exc}") from exc
            if not coverage["labels_available"]["train"]:
                raise HTTPException(status_code=409, detail="训练集图片或标签缺失，无法确认类别覆盖，请检查数据集。")
            split_counts = {
                item["class_name"]: {
                    split: int((item["splits"].get(split) or {}).get("instance_count", 0))
                    for split in ("train", "val", "test")
                }
                for item in coverage["classes"]
            }
        weight_mapping = None
        candidate = None
        if req.base_weight_source is not None:
            weight_mapping, candidate = mapping_for(req.base_weight_source, req.base_weight_ref, req.dataset_release_id, selected_classes, class_aliases, uploaded_weight_classes)
            if candidate is not None:
                req = req.model_copy(update={"base_model": candidate["path"]})

        # Zero-instance classes are only a hard blocker when every split is
        # empty AND the selected base weight is known not to carry that class.
        # Continuing an old production model whose dataset has no train rows
        # for a class (or starting from scratch) stays a warning.
        weight_classes = weight_mapping["weight_classes"] if weight_mapping else None
        weight_known = weight_classes is not None
        weight_class_keys = {
            str(name).strip().casefold()
            for name in (weight_classes or [])
        }
        zero_instance_warnings: list[str] = []
        blocked_classes: list[str] = []
        for class_name in selected_classes:
            counts = split_counts.get(class_name, {"train": 0, "val": 0, "test": 0})
            if counts["train"] > 0:
                continue
            label = task_display_names.get(class_name)
            display = f"{label}（{class_name}）" if label else class_name
            weight_has_class = weight_known and class_name.strip().casefold() in weight_class_keys
            has_eval_instances = counts["val"] > 0 or counts["test"] > 0
            if weight_known and not weight_has_class and not has_eval_instances:
                blocked_classes.append(display)
                continue
            if weight_has_class:
                zero_instance_warnings.append(f"「{display}」训练集无实例，续训将沿用基础权重能力")
            elif has_eval_instances:
                zero_instance_warnings.append(f"「{display}」训练集无实例，但验证/测试集有实例，训练时该类别可能学不到")
            elif req.base_weight_source is None:
                zero_instance_warnings.append(f"「{display}」训练集无实例，从零训练该类别学不到")
            else:
                zero_instance_warnings.append(f"「{display}」训练集无实例，基础权重类别未知，训练时该类别可能学不到")
        if blocked_classes:
            raise HTTPException(
                status_code=409,
                detail="以下类别在训练集、验证集、测试集中都没有实例，且所选基础权重不包含这些类别："
                + "、".join(blocked_classes)
                + "。请补标注后发布新版本、取消选择这些类别，或更换包含这些类别的基础权重。",
            )
        if weight_mapping is not None and weight_mapping["requires_confirmation"] and not req.weight_mapping_confirmed:
            weight_names = "、".join(weight_mapping["weight_classes"] or []) or "未知"
            training_names = "、".join(weight_mapping["training_classes"])
            raise HTTPException(status_code=409, detail=f"权重类别：{weight_names}；训练类别：{training_names}。类别不一致或未知，请确认类别映射后再开启新训练")
        try:
            resource_policy.validate_request(
                req.task_type,
                req.device,
                batch=req.batch,
                image_size=req.image_size,
            )
            prepare_training_storage()
        except UnsafeTrainingConfiguration as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except InsufficientTrainingStorage as exc:
            raise HTTPException(status_code=409, detail=exc.as_detail()) from exc
        except InsufficientTrainingMemory as exc:
            raise HTTPException(status_code=409, detail=exc.as_detail()) from exc
        run = training_repository.create(
            TrainingRunSpec(
                name=req.name,
                task_type=req.task_type,
                dataset_release_id=req.dataset_release_id,
                base_model=req.base_model,
                epochs=req.epochs,
                batch=req.batch,
                image_size=req.image_size,
                device=req.device,
                selected_classes=tuple(selected_classes),
                class_aliases=class_aliases,
                base_weight_source=req.base_weight_source,
                base_weight_ref=req.base_weight_ref,
                weight_mapping=weight_mapping,
                weight_mapping_confirmed=req.weight_mapping_confirmed,
                preset_id=req.preset_id,
                patience=req.patience,
                optimizer=req.optimizer,
                close_mosaic=req.close_mosaic,
                augment_profile=req.augment_profile,
                augmentation=req.augmentation.model_dump() if hasattr(req.augmentation, "model_dump") else dict(req.augmentation),
                lr0=req.lr0,
                seed=req.seed,
                deterministic=req.deterministic,
                warnings=tuple(zero_instance_warnings),
            ),
            run_id=f"training-{uuid.uuid4().hex}",
        )
        run = start_training_child(
            run,
            dataset_release_path=release_path,
            data_yaml_path=data_yaml_path,
        )
        return _training_response(run)

    @app.post(
        "/api/training-runs",
        response_model=TrainingRunResponse,
        status_code=201,
    )
    def create_training_run(req: TrainingRunCreateRequest, request: Request) -> TrainingRunResponse:
        base_model_path = Path(req.base_model).expanduser()
        if req.base_weight_source == "official":
            allowed_official = {f"{model}{suffix}.pt" for model in ("yolov8n", "yolov8s", "yolo11n", "yolo11s", "yolo26n", "yolo26s") for suffix in ("", "-seg")}
            if req.base_model not in allowed_official:
                raise HTTPException(status_code=422, detail="请选择官方权重列表中的模型")
        if req.base_weight_source == "upload":
            raise HTTPException(status_code=422, detail="上传权重请使用上传接口")
        if req.base_weight_source in {"history_run", "model_version"}:
            if not req.base_weight_ref:
                raise HTTPException(status_code=422, detail="请选择权重来源记录")
            candidate = next((item for item in weight_candidates(req.dataset_release_id)
                              if item["source"] == req.base_weight_source and item["id"] == req.base_weight_ref), None)
            if candidate and Path(candidate["path"]).resolve().is_relative_to((root / "model-weights" / "uploads").resolve()):
                require_operator(request)
        elif base_model_path.parent != Path("."):
            allowed_roots = [root / "model-weights"]
            configured_model_dir = os.environ.get("YOLO_FACTORY_MODEL_DIR")
            if configured_model_dir:
                allowed_roots.append(Path(configured_model_dir))
            resolved = base_model_path.resolve()
            if resolved.is_relative_to((root / "model-weights" / "uploads").resolve()):
                require_operator(request)
            if not any(resolved == allowed.resolve() or resolved.is_relative_to(allowed.resolve()) for allowed in allowed_roots):
                raise HTTPException(status_code=403, detail="base model path is outside managed model directories")
            req = req.model_copy(update={"base_model": str(resolved)})
        release_warm_models()
        return start_training_run(req)

    @app.post(
        "/api/training-runs/upload",
        response_model=TrainingRunResponse,
        status_code=201,
        dependencies=[Depends(require_operator)],
    )
    async def create_training_run_with_weight(
        name: str = Form(...),
        task_type: str = Form(...),
        dataset_release_id: str = Form(...),
        epochs: int = Form(...),
        batch: int = Form(...),
        image_size: int = Form(...),
        device: str = Form(...),
        selected_classes: str = Form("[]"),
        class_aliases: str = Form("{}"),
        preset_id: str = Form("custom"),
        patience: int = Form(20),
        optimizer: str = Form("auto"),
        close_mosaic: int = Form(10),
        augment_profile: str = Form("standard"),
        augmentation: str = Form("{}"),
        base_model_file: UploadFile = File(...),
        base_weight_source: str | None = Form(None),
        weight_mapping_confirmed: bool = Form(False),
    ) -> TrainingRunResponse:
        require_compute_idle()
        if base_weight_source not in (None, "upload"):
            raise HTTPException(status_code=422, detail="上传接口的权重来源必须为 upload")
        filename = safe_upload_name(base_model_file, {".pt"}, "model weight")
        staging_dir = root / "model-weights" / "uploads" / uuid.uuid4().hex
        destination = staging_dir / filename
        try:
            if await save_uploaded_file(base_model_file, destination) == 0:
                raise HTTPException(status_code=422, detail="model weight file is empty")
            try:
                parsed_classes = json.loads(selected_classes)
                parsed_aliases = json.loads(class_aliases)
                parsed_augmentation = json.loads(augmentation)
                if not isinstance(parsed_classes, list) or not isinstance(parsed_aliases, dict) or not isinstance(parsed_augmentation, dict):
                    raise ValueError
            except (json.JSONDecodeError, ValueError) as exc:
                raise HTTPException(status_code=422, detail="selected_classes or class_aliases is invalid JSON") from exc
            req = TrainingRunCreateRequest(
                name=name,
                task_type=task_type,
                dataset_release_id=dataset_release_id,
                base_model=str(destination.resolve()),
                base_weight_source=base_weight_source,
                weight_mapping_confirmed=weight_mapping_confirmed,
                epochs=epochs,
                batch=batch,
                image_size=image_size,
                device=device,
                selected_classes=parsed_classes,
                class_aliases=parsed_aliases,
                preset_id=preset_id,
                patience=patience,
                optimizer=optimizer,
                close_mosaic=close_mosaic,
                augment_profile=augment_profile,
                augmentation=parsed_augmentation,
            )
            uploaded_classes = await safe_inspect_weight(destination) if base_weight_source == "upload" else None
            release_warm_models()
            return start_training_run(req, uploaded_classes)
        except Exception:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise

    @app.get("/api/training-runs", response_model=list[TrainingRunResponse])
    def training_runs(
        status: str | None = None,
        limit: int | None = Query(default=None, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> list[TrainingRunResponse]:
        sync_active_training_progress()
        return [_training_response(run) for run in training_repository.list(status=status, limit=limit, offset=offset)]

    training_status_groups = {
        "active": ("queued", "running", "evaluating", "exporting", "verifying"),
        "done": ("completed",),
        "problem": ("failed", "interrupted", "cancelled"),
    }

    @app.get("/api/training-runs/page", response_model=TrainingRunPage)
    def training_runs_page(
        group: str = Query(default="all", pattern="^(all|active|done|problem)$"),
        task_type: str | None = Query(default=None, pattern="^(detect|segment)$"),
        search: str | None = Query(default=None, max_length=120),
        limit: int = Query(default=20, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
    ) -> TrainingRunPage:
        """Paginated training runs with whole-collection counts.

        The page needs accurate tab counters and summary cards without
        downloading every run, so totals come from one grouped query. A name
        search narrows the page and its total, while the tab counters keep
        describing the whole collection.
        """
        sync_active_training_progress()
        statuses = None if group == "all" else training_status_groups[group]
        items = training_repository.list_page(
            task_type=task_type,
            statuses=statuses,
            search=search,
            limit=limit,
            offset=offset,
        )
        raw = training_repository.status_counts(task_type=task_type)
        active = sum(raw.get(status, 0) for status in training_status_groups["active"])
        done = sum(raw.get(status, 0) for status in training_status_groups["done"])
        problem = sum(raw.get(status, 0) for status in training_status_groups["problem"])
        training = sum(
            raw.get(status, 0)
            for status in ("running", "evaluating", "exporting", "verifying")
        )
        queued = raw.get("queued", 0)
        total = training_repository.count_page(task_type=task_type, statuses=statuses, search=search)
        latest = training_repository.latest_completed(task_type=task_type)
        return TrainingRunPage(
            items=[_training_response(run) for run in items],
            total=total,
            limit=limit,
            offset=offset,
            counts=TrainingRunStatusCounts(
                all=sum(raw.values()),
                active=active,
                done=done,
                problem=problem,
                training=training,
                queued=queued,
            ),
            latest_completed=_training_response(latest) if latest is not None else None,
        )

    @app.get("/api/training-runs/watch", response_model=TrainingRunWatch)
    def training_runs_watch(
        window_minutes: int = Query(default=15, ge=1, le=120),
    ) -> TrainingRunWatch:
        """Active runs plus recent completions for the shell's notifier.

        The progress sync matters here: without it a run that ended while the
        user was on another page would still read "running" in the registry,
        and the notification would never fire.
        """
        sync_active_training_progress()
        since = datetime.now(timezone.utc) - timedelta(minutes=window_minutes)
        runs = training_repository.watch(finished_since=since)
        return TrainingRunWatch(
            items=[
                TrainingRunWatchItem(
                    id=run.id,
                    name=run.spec.name,
                    task_type=run.spec.task_type,
                    status=run.status,
                    progress=run.progress,
                    message=run.message,
                    finished_at=run.finished_at,
                    epoch=run.epoch,
                    total_epochs=run.total_epochs,
                    metrics=run.metrics,
                    updated_at=run.updated_at,
                )
                for run in runs
            ],
            window_minutes=window_minutes,
        )

    @app.get("/api/training-runs/{run_id}", response_model=TrainingRunResponse)
    def training_run(run_id: str) -> TrainingRunResponse:
        try:
            sync_active_training_progress()
            return _training_response(training_repository.get_required(run_id))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="training run not found") from exc

    @app.get("/api/training-runs/{run_id}/details")
    def training_run_details(run_id: str) -> dict:
        try:
            run = training_repository.get_required(run_id)
            if run.status in {"running", "evaluating", "exporting", "verifying"}:
                sync_active_training_progress()
                run = training_repository.get_required(run_id)
            return build_training_details(run, root, registry)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="training run not found") from exc

    @app.post("/api/training-runs/{run_id}/reproduce", response_model=TrainingRunResponse, status_code=201, dependencies=[Depends(require_operator)])
    def reproduce_training_run(run_id: str) -> TrainingRunResponse:
        require_compute_idle()
        try:
            source = training_repository.get_required(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="训练记录不存在") from exc
        if source.status != "completed":
            raise HTTPException(status_code=409, detail="训练尚未完成或其他训练正在运行")
        if any(run.status in {"queued", "running", "evaluating", "exporting", "verifying"} for run in training_repository.list()):
            raise HTTPException(status_code=409, detail="训练尚未完成或其他训练正在运行")
        try:
            resource_policy.validate_request(source.spec.task_type, source.spec.device, batch=source.spec.batch, image_size=source.spec.image_size)
            prepare_training_storage()
        except UnsafeTrainingConfiguration as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except (InsufficientTrainingStorage, InsufficientTrainingMemory) as exc:
            raise HTTPException(status_code=409, detail=exc.as_detail()) from exc
        with session_scope(registry) as session:
            release = session.get(DatasetRelease, source.spec.dataset_release_id)
            if release is None or release.status != "published":
                raise HTTPException(status_code=409, detail="数据集或训练目录不可用")
            release_path = (root / release.release_path).resolve()
            data_yaml_path = release_path / "data.yaml"
            if not data_yaml_path.is_file():
                raise HTTPException(status_code=409, detail="数据集或训练目录不可用")
        spec = replace(source.spec, name=f"{source.spec.name} 复跑验证", source_run_id=source.id, execution_mode="train", retry_strategy="reproduce", request_id=None)
        child = training_repository.create(spec, run_id=f"training-{uuid.uuid4().hex}")
        release_warm_models()
        return _training_response(start_training_child(child, dataset_release_path=release_path, data_yaml_path=data_yaml_path))

    @app.get("/api/training-runs/{run_id}/reproducibility")
    def training_reproducibility(run_id: str, baseline: str) -> dict:
        from yolo_factory.training.reproducibility import compare_runs
        try:
            run = training_repository.get_required(run_id)
            original = training_repository.get_required(baseline)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="训练记录不存在") from exc
        if run.status != "completed" or original.status != "completed":
            raise HTTPException(status_code=409, detail="两次训练均完成后才能比较")
        if not run.run_directory or not original.run_directory:
            raise HTTPException(status_code=409, detail="数据集或训练目录不可用")
        try:
            return compare_runs(Path(original.run_directory), Path(run.run_directory))
        except (OSError, ValueError, TypeError) as exc:
            raise HTTPException(status_code=409, detail=f"无法比较训练结果：{exc}") from exc

    @app.post("/api/training-runs/{run_id}/retry", response_model=TrainingRunResponse, status_code=201, dependencies=[Depends(require_operator)])
    def retry_training_run(run_id: str, req: TrainingRetryRequest, response: Response) -> TrainingRunResponse:
        existing = training_repository.find_retry(run_id, req.request_id, execution_mode="train")
        if existing is not None:
            response.status_code = 200
            return _training_response(existing)
        require_compute_idle()
        try:
            source = training_repository.get_required(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="training run not found") from exc
        if source.status != "failed":
            raise HTTPException(status_code=409, detail="only failed training runs can be retried")
        details = build_training_details(source, root, registry)
        diagnostic = details.get("failure_diagnostic") or {}
        plan = plan_safe_retry(
            task_type=source.spec.task_type,
            device=source.spec.device,
            batch=source.spec.batch,
            image_size=source.spec.image_size,
            failure_code=diagnostic.get("code", "runner_failed"),
        )
        if not plan.allowed:
            raise HTTPException(status_code=409, detail=plan.reason)
        if any(run.status in {"running", "evaluating", "exporting", "verifying"} for run in training_repository.list()):
            raise HTTPException(status_code=409, detail="another training run is active")
        try:
            resource_policy.validate_request(
                source.spec.task_type, source.spec.device,
                batch=plan.batch, image_size=plan.image_size,
            )
            prepare_training_storage()
        except UnsafeTrainingConfiguration as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except InsufficientTrainingStorage as exc:
            raise HTTPException(status_code=409, detail=exc.as_detail()) from exc
        except InsufficientTrainingMemory as exc:
            raise HTTPException(status_code=409, detail=exc.as_detail()) from exc
        with session_scope(registry) as session:
            release = session.get(DatasetRelease, source.spec.dataset_release_id)
            if release is None or release.status != "published":
                raise HTTPException(status_code=409, detail="source dataset release is no longer available")
            release_path = (root / release.release_path).resolve()
            data_yaml_path = release_path / "data.yaml"
            if not data_yaml_path.is_file():
                raise HTTPException(status_code=409, detail="source dataset data.yaml is missing")
        retry_number = len(training_repository.related(run_id)) + 1
        child = training_repository.create(
            TrainingRunSpec(
                name=f"{source.spec.name} 安全重试 {retry_number}",
                task_type=source.spec.task_type,
                dataset_release_id=source.spec.dataset_release_id,
                base_model=source.spec.base_model,
                epochs=source.spec.epochs,
                batch=plan.batch,
                image_size=plan.image_size,
                device=source.spec.device,
                selected_classes=source.spec.selected_classes,
                class_aliases=source.spec.class_aliases,
                source_run_id=source.id,
                execution_mode="train",
                retry_strategy=req.strategy,
                request_id=req.request_id,
                preset_id=plan.preset_id,
                patience=source.spec.patience,
                optimizer=source.spec.optimizer,
                close_mosaic=source.spec.close_mosaic,
                augment_profile=source.spec.augment_profile,
                augmentation=source.spec.augmentation,
                lr0=source.spec.lr0,
                seed=source.spec.seed,
                deterministic=source.spec.deterministic,
            ),
            run_id=f"training-{uuid.uuid4().hex}",
        )
        release_warm_models()
        child = start_training_child(
            child, dataset_release_path=release_path, data_yaml_path=data_yaml_path,
        )
        return _training_response(child)

    @app.post(
        "/api/training-runs/{run_id}/resume",
        response_model=TrainingRunResponse,
        status_code=201,
        dependencies=[Depends(require_operator)],
    )
    def resume_training_run(run_id: str, req: TrainingResumeRequest, response: Response) -> TrainingRunResponse:
        existing = training_repository.find_retry(run_id, req.request_id, execution_mode="resume")
        if existing is not None:
            response.status_code = 200
            return _training_response(existing)
        require_compute_idle()
        try:
            source = training_repository.get_required(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="training run not found") from exc
        if source.status not in {"interrupted", "failed"}:
            raise HTTPException(status_code=409, detail="only interrupted or failed training runs can be resumed")
        last_weight = _resume_point(source)
        if last_weight is None:
            raise HTTPException(
                status_code=409,
                detail="last.pt is missing or has already finished all epochs; this run cannot be resumed",
            )
        if any(run.status in {"running", "evaluating", "exporting", "verifying"} for run in training_repository.list()):
            raise HTTPException(status_code=409, detail="another training run is active")
        try:
            resource_policy.validate_request(
                source.spec.task_type, source.spec.device,
                batch=source.spec.batch, image_size=source.spec.image_size,
            )
            prepare_training_storage()
        except UnsafeTrainingConfiguration as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except InsufficientTrainingStorage as exc:
            raise HTTPException(status_code=409, detail=exc.as_detail()) from exc
        except InsufficientTrainingMemory as exc:
            raise HTTPException(status_code=409, detail=exc.as_detail()) from exc
        with session_scope(registry) as session:
            release = session.get(DatasetRelease, source.spec.dataset_release_id)
            if release is None or release.status != "published":
                raise HTTPException(status_code=409, detail="source dataset release is no longer available")
            release_path = (root / release.release_path).resolve()
            data_yaml_path = release_path / "data.yaml"
            if not data_yaml_path.is_file():
                raise HTTPException(status_code=409, detail="source dataset data.yaml is missing")
        resume_number = len(training_repository.related(run_id)) + 1
        child = training_repository.create(
            TrainingRunSpec(
                name=f"{source.spec.name} 续训 {resume_number}",
                task_type=source.spec.task_type,
                dataset_release_id=source.spec.dataset_release_id,
                base_model=str(last_weight),
                epochs=source.spec.epochs,
                batch=source.spec.batch,
                image_size=source.spec.image_size,
                device=source.spec.device,
                selected_classes=source.spec.selected_classes,
                class_aliases=source.spec.class_aliases,
                source_run_id=source.id,
                execution_mode="resume",
                retry_strategy="resume",
                request_id=req.request_id,
                preset_id=source.spec.preset_id,
                patience=source.spec.patience,
                optimizer=source.spec.optimizer,
                close_mosaic=source.spec.close_mosaic,
                augment_profile=source.spec.augment_profile,
                augmentation=source.spec.augmentation,
                lr0=source.spec.lr0,
                seed=source.spec.seed,
                deterministic=source.spec.deterministic,
            ),
            run_id=f"training-{uuid.uuid4().hex}",
        )
        release_warm_models()
        resumed = start_training_child(
            child, dataset_release_path=release_path, data_yaml_path=data_yaml_path,
        )
        return _training_response(resumed)

    @app.post(
        "/api/training-runs/{run_id}/recover-evaluation",
        response_model=TrainingRunResponse,
        status_code=201,
        dependencies=[Depends(require_operator)],
    )
    def recover_training_evaluation(run_id: str) -> TrainingRunResponse:
        try:
            source = training_repository.get_required(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="training run not found") from exc
        if source.status != "failed":
            raise HTTPException(status_code=409, detail="only failed training runs can recover evaluation")
        details = build_training_details(source, root, registry)
        recovery = details.get("recovery_options") or {}
        if not recovery.get("can_evaluate_best") or not recovery.get("best_weight_path"):
            raise HTTPException(status_code=409, detail=recovery.get("reason", "best weight cannot be evaluated"))
        require_compute_idle()
        if any(run.status in {"running", "evaluating", "exporting", "verifying"} for run in training_repository.list()):
            raise HTTPException(status_code=409, detail="another training run is active")
        try:
            resource_policy.validate_request(
                source.spec.task_type, source.spec.device,
                batch=source.spec.batch, image_size=source.spec.image_size,
            )
            prepare_training_storage()
        except UnsafeTrainingConfiguration as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except InsufficientTrainingStorage as exc:
            raise HTTPException(status_code=409, detail=exc.as_detail()) from exc
        except InsufficientTrainingMemory as exc:
            raise HTTPException(status_code=409, detail=exc.as_detail()) from exc
        with session_scope(registry) as session:
            release = session.get(DatasetRelease, source.spec.dataset_release_id)
            if release is None or release.status != "published":
                raise HTTPException(status_code=409, detail="source dataset release is no longer available")
            release_path = (root / release.release_path).resolve()
            data_yaml_path = release_path / "data.yaml"
        best_weight = (root / recovery["best_weight_path"]).resolve()
        try:
            best_weight.relative_to(Path(source.run_directory).resolve())
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=409, detail="best weight is outside the failed run directory") from exc
        recovery_number = len(training_repository.related(run_id)) + 1
        child = training_repository.create(
            TrainingRunSpec(
                name=f"{source.spec.name} 恢复评估 {recovery_number}",
                task_type=source.spec.task_type,
                dataset_release_id=source.spec.dataset_release_id,
                base_model=str(best_weight),
                epochs=source.spec.epochs,
                batch=source.spec.batch,
                image_size=source.spec.image_size,
                device=source.spec.device,
                selected_classes=source.spec.selected_classes,
                class_aliases=source.spec.class_aliases,
                source_run_id=source.id,
                execution_mode="evaluate_existing",
                preset_id=source.spec.preset_id,
                patience=source.spec.patience,
                optimizer=source.spec.optimizer,
                close_mosaic=source.spec.close_mosaic,
                augment_profile=source.spec.augment_profile,
                augmentation=source.spec.augmentation,
                lr0=source.spec.lr0,
                seed=source.spec.seed,
                deterministic=source.spec.deterministic,
            ),
            run_id=f"training-{uuid.uuid4().hex}",
        )
        child = start_training_child(
            child, dataset_release_path=release_path, data_yaml_path=data_yaml_path,
        )
        return _training_response(child)

    @app.post("/api/training-runs/{run_id}/refresh", response_model=TrainingRunResponse)
    def refresh_training_run(run_id: str) -> TrainingRunResponse:
        try:
            return _training_response(training_executor.refresh(run_id))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="training run not found") from exc

    @app.post("/api/training-runs/{run_id}/cancel", response_model=TrainingRunResponse)
    def cancel_training_run(run_id: str) -> TrainingRunResponse:
        try:
            return _training_response(training_executor.cancel(run_id))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="training run not found") from exc
        except InvalidTrainingTransition as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ProcessOwnershipError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.patch("/api/training-runs/{run_id}/note", response_model=TrainingRunResponse)
    def update_training_run_note(run_id: str, req: TrainingRunNoteRequest) -> TrainingRunResponse:
        """Attach the operator's remark to a run, finished or not.

        The note is the only mutable field on a historical run: conclusions
        like "this weight is the one to ship" belong next to the record, and
        they must be editable long after training ended.
        """
        try:
            return _training_response(training_repository.update_note(run_id, req.note))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="training run not found") from exc

    @app.delete("/api/training-runs/{run_id}", status_code=204, dependencies=[Depends(require_operator)])
    def delete_training_run(run_id: str, delete_artifacts: bool = False, cascade: bool = False) -> Response:
        try:
            run = training_repository.get_required(run_id)
            uploaded_weight_directory = None
            if delete_artifacts:
                with session_scope(registry) as session:
                    record = session.get(TrainingRunRecord, run_id)
                    managed_directories = managed_uploaded_weight_directories(
                        session,
                        [record] if record is not None else [],
                    )
                uploaded_weight_directory = managed_directories[0] if managed_directories else None
            if cascade:
                if run.status in {"queued", "running", "evaluating", "exporting", "verifying"}:
                    raise HTTPException(status_code=409, detail="active training runs cannot be cascade deleted")
                run_artifacts = [Path(run.run_directory).resolve()] if delete_artifacts and run.run_directory else []
                if uploaded_weight_directory is not None:
                    run_artifacts.append(uploaded_weight_directory)
                validate_artifact_paths(run_artifacts)
                with session_scope(registry) as session:
                    model_ids = list(session.scalars(select(ModelVersionRecord.id).where(ModelVersionRecord.training_run_id == run_id)))
                    artifact_paths = delete_downstream_records(session, model_ids, delete_artifacts=delete_artifacts)
                    record = session.get(TrainingRunRecord, run_id)
                    if record is not None:
                        artifact_paths.extend(run_artifacts)
                        session.delete(record)
                validate_artifact_paths(artifact_paths)
                remove_artifact_paths(artifact_paths)
                return Response(status_code=204)
            artifact_directories = [Path(run.run_directory).resolve()] if delete_artifacts and run.run_directory else []
            if uploaded_weight_directory is not None:
                artifact_directories.append(uploaded_weight_directory)
            for artifact_directory in artifact_directories:
                try:
                    artifact_directory.relative_to(root.resolve())
                except ValueError as exc:
                    raise HTTPException(status_code=409, detail="training artifacts are outside storage root") from exc
            training_repository.delete(run_id)
            for artifact_directory in artifact_directories:
                if artifact_directory.is_dir():
                    shutil.rmtree(artifact_directory)
            return Response(status_code=204)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="training run not found") from exc
        except (ActiveTrainingRunDeletion, ReferencedTrainingRunDeletion) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/model-versions", response_model=ModelVersionResponse, status_code=201)
    def create_model_version(req: ModelVersionCreateRequest) -> ModelVersionResponse:
        try:
            run = training_repository.get_required(req.training_run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="training run not found") from exc
        if run.status != "completed":
            raise HTTPException(status_code=409, detail="training run is not completed")
        best_pt = run.artifacts.get("best_pt")
        if not best_pt or not Path(best_pt).is_file():
            raise HTTPException(status_code=409, detail="training run best.pt is missing")
        quality_report = None
        if run.run_directory:
            quality_path = Path(run.run_directory) / "quality-report.json"
            test_metrics_path = Path(run.run_directory) / "test-metrics.json"
            if quality_path.is_file() and test_metrics_path.is_file():
                try:
                    quality_report = json.loads(quality_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    quality_report = None
        try:
            model = model_repository.create(
                ModelVersionSpec(
                    name=req.name,
                    version=req.version,
                    task_type=run.spec.task_type,
                    training_run_id=run.id,
                    dataset_release_id=run.spec.dataset_release_id,
                    selected_classes=run.spec.selected_classes,
                    class_aliases=run.spec.class_aliases,
                    pt_path=best_pt,
                    metrics=run.metrics,
                    quality_report=quality_report,
                ),
                model_id=f"model-{uuid.uuid4().hex}",
            )
        except DuplicateModelRegistration as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return _model_response(model)

    @app.get("/api/model-versions", response_model=list[ModelVersionResponse])
    def model_versions(
        status: str | None = None,
        limit: int | None = Query(default=None, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> list[ModelVersionResponse]:
        return [_model_response(model) for model in model_repository.list(status=status, limit=limit, offset=offset)]

    @app.get("/api/model-versions/{model_id}", response_model=ModelVersionResponse)
    def model_version(model_id: str) -> ModelVersionResponse:
        try:
            return _model_response(model_repository.get_required(model_id))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="model version not found") from exc

    @app.get("/api/model-versions/{model_id}/gate-report", response_model=ModelGateReportResponse)
    def model_gate_report(model_id: str) -> ModelGateReportResponse:
        try:
            model = model_repository.get_required(model_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="model version not found") from exc
        if not model.gate_report_path:
            return ModelGateReportResponse(available=False, reason="not_generated")

        report_path = Path(model.gate_report_path)
        if not report_path.is_absolute():
            report_path = root / report_path
        report_path = report_path.resolve()
        try:
            report_path.relative_to(root)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail="model gate report is outside storage root") from exc
        if not report_path.is_file():
            return ModelGateReportResponse(available=False, reason="missing")
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=409, detail="model gate report is invalid") from exc
        if not isinstance(report, dict):
            raise HTTPException(status_code=409, detail="model gate report is invalid")
        return ModelGateReportResponse(available=True, report=report)

    @app.get("/api/model-versions/{model_id}/gate-runs", response_model=list[ModelGateRunResponse])
    def model_gate_runs(model_id: str) -> list[ModelGateRunResponse]:
        try:
            model = model_repository.get_required(model_id)
            runs = list_gate_runs(
                root,
                model_id,
                Path(model.gate_report_path) if model.gate_report_path else None,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="model version not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return [ModelGateRunResponse.model_validate(run) for run in runs]

    @app.delete(
        "/api/model-versions/{model_id}/gate-runs/{run_id}",
        response_model=ModelGateRunDeleteResponse,
    )
    def delete_model_gate_run(model_id: str, run_id: str) -> ModelGateRunDeleteResponse:
        try:
            model = model_repository.get_required(model_id)
            directory = gate_run_directory(root, model_id, run_id)
            runs = list_gate_runs(
                root,
                model_id,
                Path(model.gate_report_path) if model.gate_report_path else None,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="model version not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        target = next((run for run in runs if run["id"] == run_id), None)
        if target is None or directory.is_symlink() or not directory.is_dir():
            raise HTTPException(status_code=404, detail="model gate run not found")
        if target["active"] and model.status == "published":
            raise HTTPException(
                status_code=409,
                detail="published model is using this gate run; archive it or run a newer gate before deletion",
            )

        fallback_run_id = None
        updated = model
        if target["active"]:
            fallback = next(
                (
                    run for run in runs
                    if run["id"] != run_id and run["status"] != "incomplete" and run["onnx"] is not None
                ),
                None,
            )
            if fallback is None:
                updated = model_repository.clear_gate_run(model_id)
            else:
                result = read_gate_run_result(root, model_id, fallback["id"])
                if result is None:
                    raise HTTPException(status_code=409, detail="fallback gate report is unavailable")
                artifacts = dict(result.get("artifacts") or {})
                artifacts["onnx"] = dict(fallback["onnx"])
                updated = model_repository.activate_gate_run(
                    model_id,
                    gates=dict(result.get("gates") or {}),
                    artifacts=artifacts,
                    environment=dict(result.get("environment") or {}),
                    gate_report_path=str(gate_run_directory(root, model_id, fallback["id"]) / "result.json"),
                )
                fallback_run_id = fallback["id"]

        deleted_size = int(target["total_size_bytes"])
        try:
            shutil.rmtree(directory)
        except OSError as exc:
            raise HTTPException(
                status_code=500,
                detail=f"gate references were updated but files could not be removed: {exc}",
            ) from exc
        return ModelGateRunDeleteResponse(
            deleted_run_id=run_id,
            deleted_size_bytes=deleted_size,
            fallback_run_id=fallback_run_id,
            model=_model_response(updated),
        )

    @app.post("/api/model-versions/{model_id}/gates", response_model=ModelVersionResponse)
    @heavy_operation("model-gates")
    def run_model_gates(model_id: str) -> ModelVersionResponse:
        if any(run.status in {"running", "evaluating", "exporting", "verifying"} for run in training_repository.list()):
            raise HTTPException(status_code=409, detail="another GPU operation is active")
        if any(run["status"] in {"queued", "running"} for run in inference_repository.list()):
            raise HTTPException(status_code=409, detail="another GPU operation is active")
        try:
            model = model_repository.get_required(model_id)
            run = training_repository.get_required(model.spec.training_run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="model version not found") from exc
        if not Path(model.spec.pt_path).is_file():
            raise HTTPException(status_code=409, detail="model PT artifact is missing")
        with session_scope(registry) as session:
            release = session.get(DatasetRelease, model.spec.dataset_release_id)
            if release is None:
                raise HTTPException(status_code=409, detail="dataset release is missing")
            data_yaml = (root / release.release_path / "data.yaml").resolve()
            if not data_yaml.is_file():
                raise HTTPException(status_code=409, detail="dataset release data.yaml is missing")
        release_warm_models()
        try:
            result, report_path = gate_executor.run(model_id, {
                "model_id": model_id,
                "task_type": model.spec.task_type,
                "pt_path": model.spec.pt_path,
                "data_yaml_path": str(data_yaml),
                "image_size": run.spec.image_size,
                "device": run.spec.device,
            })
        except ModelGateCancelled as exc:
            # Cancellation is a user decision, not a gate failure: the model
            # keeps its previous gate record and the client gets a 409 it can
            # show as "cancelled" instead of an error.
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ModelGateError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        updated = model_repository.update_gates(
            model_id,
            result["gates"],
            artifacts=result.get("artifacts", {}),
            environment=result.get("environment", {}),
            gate_report_path=str(report_path),
        )
        return _model_response(updated)

    @app.get("/api/model-versions/{model_id}/gates/status")
    def model_gate_status(model_id: str) -> dict:
        try:
            model_repository.get_required(model_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="model version not found") from exc
        is_running = getattr(gate_executor, "is_running", None)
        return {"model_id": model_id, "running": bool(callable(is_running) and is_running(model_id))}

    @app.post("/api/model-versions/{model_id}/gates/cancel", status_code=202)
    def cancel_model_gates(model_id: str) -> dict:
        if not hasattr(gate_executor, "cancel") or not gate_executor.cancel(model_id):
            raise HTTPException(status_code=409, detail="model gate is not currently running")
        return {"model_id": model_id, "status": "cancellation_requested"}

    @app.post("/api/model-versions/{model_id}/publish", response_model=ModelVersionResponse, dependencies=[Depends(require_operator)])
    def publish_model(model_id: str) -> ModelVersionResponse:
        try:
            return _model_response(model_repository.publish(model_id))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="model version not found") from exc
        except InvalidModelTransition as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/model-versions/{model_id}/archive", response_model=ModelVersionResponse)
    def archive_model(model_id: str) -> ModelVersionResponse:
        try:
            return _model_response(model_repository.archive(model_id))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="model version not found") from exc
        except InvalidModelTransition as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/model-versions/{model_id}/export", dependencies=[Depends(require_operator)])
    def export_model_version(model_id: str) -> Response:
        try:
            model = model_repository.get_required(model_id)
            payload, filename = build_release_bundle(root, model)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="model version not found") from exc
        except ReleaseBundleError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return Response(
            content=payload,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.delete("/api/model-versions/{model_id}", status_code=204, dependencies=[Depends(require_operator)])
    def delete_model(model_id: str, delete_artifacts: bool = False, cascade: bool = False) -> Response:
        try:
            model = model_repository.get_required(model_id)
            if cascade:
                with session_scope(registry) as session:
                    artifact_paths = delete_downstream_records(session, [model_id], delete_artifacts=delete_artifacts)
                validate_artifact_paths(artifact_paths)
                remove_artifact_paths(artifact_paths)
                return Response(status_code=204)
            artifact_paths: list[Path] = []
            if delete_artifacts:
                # Training weights are shared by all model versions for a run.
                # Only model-owned gate artifacts may be removed here.
                candidates = [
                    artifact.get("path", "")
                    for name, artifact in model.artifacts.items()
                    if name != "pt"
                ]
                for value in candidates:
                    if not value:
                        continue
                    candidate = Path(value).resolve()
                    try:
                        candidate.relative_to(root.resolve())
                    except ValueError as exc:
                        raise HTTPException(status_code=409, detail="model artifacts are outside storage root") from exc
                    artifact_paths.append(candidate)
            model_repository.delete(model_id)
            for artifact_path in set(artifact_paths):
                if artifact_path.is_file():
                    artifact_path.unlink()
            return Response(status_code=204)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="model version not found") from exc
        except (PublishedModelDeletion, ReferencedModelDeletion) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/imported-models", response_model=ImportedModelResponse, status_code=201, dependencies=[Depends(require_operator)])
    async def import_test_model(
        name: str = Form(...),
        task_type: str = Form(...),
        class_names: str = Form("[]"),
        file: UploadFile = File(...),
    ) -> ImportedModelResponse:
        normalized_name = name.strip()
        if not normalized_name:
            raise HTTPException(status_code=422, detail="model name must not be blank")
        if task_type not in {"detect", "segment"}:
            raise HTTPException(status_code=422, detail="task type must be detect or segment")
        filename = safe_upload_name(file, {".pt", ".onnx"}, "model file")
        artifact_format = Path(filename).suffix.lower().lstrip(".")
        try:
            provided_classes = json.loads(class_names)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=422, detail="class_names must be a JSON array") from exc
        if not isinstance(provided_classes, list) or any(not isinstance(item, str) or not item.strip() for item in provided_classes):
            raise HTTPException(status_code=422, detail="class_names must be a JSON array of non-empty strings")

        model_id = f"imported-model-{uuid.uuid4().hex}"
        model_directory = root / "imported-models" / model_id
        destination = model_directory / filename
        try:
            if await save_uploaded_file(file, destination) == 0:
                raise HTTPException(status_code=422, detail="model file is empty")
            try:
                inspected = imported_model_inspector(destination, artifact_format, task_type)
            except Exception as exc:
                raise HTTPException(status_code=422, detail=f"model file could not be loaded: {exc}") from exc
            discovered_task = str(inspected.get("task_type") or "")
            if discovered_task and discovered_task != task_type:
                raise HTTPException(status_code=422, detail=f"model task is {discovered_task}, not {task_type}")
            discovered_classes = inspected.get("class_names") or []
            effective_classes = tuple(str(item) for item in (provided_classes or discovered_classes))
            metadata = file_metadata(destination)
            model = imported_model_repository.create(
                model_id=model_id, name=normalized_name, task_type=task_type,
                artifact_format=artifact_format, original_name=filename,
                artifact_path=metadata["path"], size_bytes=metadata["size_bytes"],
                sha256=metadata["sha256"], class_names=effective_classes,
            )
            return _imported_model_response(model)
        except Exception:
            if imported_model_repository.get(model_id) is None:
                shutil.rmtree(model_directory, ignore_errors=True)
            raise

    @app.get("/api/imported-models", response_model=list[ImportedModelResponse])
    def imported_models() -> list[ImportedModelResponse]:
        return [_imported_model_response(model) for model in imported_model_repository.list()]

    @app.delete("/api/imported-models/{model_id}", status_code=204, dependencies=[Depends(require_operator)])
    def delete_imported_model(model_id: str, delete_artifact: bool = True) -> Response:
        try:
            model = imported_model_repository.get_required(model_id)
            artifact_path = require_path_within(
                Path(model.artifact_path), root / "imported-models",
                "imported model artifact is outside managed storage",
            )
            imported_model_repository.delete(model_id)
            if delete_artifact and artifact_path.is_file():
                artifact_path.unlink()
                try:
                    artifact_path.parent.rmdir()
                except OSError:
                    pass
            return Response(status_code=204)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="imported model not found") from exc
        except ReferencedImportedModelDeletion as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/inference-runs", response_model=InferenceRunResponse, status_code=201)
    def create_inference_run(req: InferenceRunCreateRequest, request: Request) -> InferenceRunResponse:
        if req.mode not in {"image", "batch", "video", "mixed"}:
            raise HTTPException(status_code=422, detail="mode must be image, batch, video or mixed")
        if req.runtime not in {"pt", "onnx"}:
            raise HTTPException(status_code=422, detail="runtime must be pt or onnx")
        if req.imported_model_id and req.runtime == "pt":
            require_operator(request)
        require_compute_idle()
        model = None
        imported_model = None
        if req.model_version_id:
            try:
                model = model_repository.get_required(req.model_version_id)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail="model version not found") from exc
            if model.status == "archived":
                raise HTTPException(status_code=409, detail="archived models cannot start new inference runs")
        else:
            try:
                imported_model = imported_model_repository.get_required(req.imported_model_id or "")
            except KeyError as exc:
                raise HTTPException(status_code=404, detail="imported model not found") from exc
        imports_root = root / "imports"
        sources = [
            require_path_within(Path(source), imports_root, "inference sources must be inside the managed imports directory")
            for source in req.sources
        ]
        if any(not source.is_file() for source in sources):
            raise HTTPException(status_code=409, detail="one or more inference sources do not exist")
        if req.mode in {"image", "video"} and len(sources) != 1:
            raise HTTPException(status_code=409, detail=f"{req.mode} mode requires exactly one source")
        if req.mode == "mixed":
            validate_mixed_inference_names([source.name for source in sources])
            if len({source.name.casefold() for source in sources}) != len(sources):
                raise HTTPException(status_code=422, detail="duplicate inference filename")
            for source in sources:
                size = source.stat().st_size
                if size == 0:
                    raise HTTPException(status_code=422, detail=f"inference file is empty: {source.name}")
        if any(run.status in {"running", "evaluating", "exporting", "verifying"} for run in training_repository.list()):
            raise HTTPException(status_code=409, detail="another GPU operation is active")
        if any(run["status"] in {"queued", "running"} for run in inference_repository.list()):
            raise HTTPException(status_code=409, detail="another GPU operation is active")

        artifact_path = None
        if model is not None:
            artifact = model.artifacts.get(req.runtime, {})
            artifact_path = artifact.get("path") if isinstance(artifact, dict) else None
            if req.runtime == "pt" and not artifact_path:
                artifact_path = model.spec.pt_path
            task_type = model.spec.task_type
        else:
            if req.runtime != imported_model.artifact_format:
                raise HTTPException(status_code=409, detail=f"imported model only provides {imported_model.artifact_format.upper()}")
            artifact_path = imported_model.artifact_path
            task_type = imported_model.task_type
        if not artifact_path or not Path(artifact_path).is_file():
            raise HTTPException(status_code=409, detail=f"model {req.runtime.upper()} artifact is missing")

        # 先解析设备再落库：没有 GPU 时 PT 请求直接 409，不留下一条失败的推理记录
        device = "cpu" if req.runtime == "onnx" else _pt_inference_device()

        confidence = req.confidence
        if confidence is None:
            recommendation = _latest_threshold_evaluation(evaluation_repository, model.id) if model is not None else None
            if recommendation is None:
                raise HTTPException(
                    status_code=422,
                    detail="该模型还没有可用的阈值推荐结果；请先在“模型评估”里跑一次阈值推荐，或直接传入具体置信度。",
                )
            confidence = float(recommendation["result"]["best"]["threshold"])

        run_id = f"inference-{uuid.uuid4().hex}"
        inference_repository.create(
            run_id=run_id,
            model_version_id=model.id if model is not None else None,
            imported_model_id=imported_model.id if imported_model is not None else None,
            mode=req.mode,
            runtime=req.runtime,
            sources=[str(source) for source in sources],
            confidence=confidence,
        )
        payload = {
            "model_version_id": model.id if model is not None else None,
            "imported_model_id": imported_model.id if imported_model is not None else None,
            "task_type": task_type,
            "artifact_path": str(Path(artifact_path).resolve()),
            "runtime": req.runtime,
            "mode": req.mode,
            "sources": [str(source) for source in sources],
            "confidence": confidence,
            "device": device,
        }
        release_warm_models()
        if hasattr(local_inference_executor, "start"):
            try:
                return _inference_response(local_inference_executor.start(run_id, payload))
            except ActiveHeavyOperationError as exc:
                inference_repository.update(run_id, "failed", progress=100, message=str(exc))
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except InferenceExecutionError as exc:
                failed = inference_repository.update(run_id, "failed", progress=100, message=str(exc))
                return _inference_response(failed)
            except Exception as exc:
                inference_repository.update(run_id, "failed", progress=100, message=f"runner failed to start: {exc}")
                raise HTTPException(status_code=500, detail="inference runner failed to start") from exc
        with heavy_operation_guard.acquire("inference"):
            inference_repository.update(run_id, "running", progress=5, message="Inference runner started")
            try:
                result, output_directory, result_path = local_inference_executor.run(run_id, payload)
            except ActiveHeavyOperationError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except InferenceExecutionError as exc:
                failed = inference_repository.update(run_id, "failed", progress=100, message=str(exc))
                return _inference_response(failed)
            except Exception as exc:
                inference_repository.update(run_id, "failed", progress=100, message=f"runner failed: {exc}")
                raise HTTPException(status_code=500, detail="inference runner failed") from exc
        completed = inference_repository.update(
            run_id,
            "completed",
            progress=100,
            message=f"Completed {len(result.get('items', []))} item(s)",
            output_directory=str(output_directory),
            result_path=str(result_path),
        )
        return _inference_response(completed)

    def validate_mixed_inference_names(names: list[str]) -> None:
        images = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
        videos = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
        if not names:
            raise HTTPException(status_code=422, detail="mixed mode requires at least one file")
        suffixes = [Path(name).suffix.lower() for name in names]
        if any(ext not in images | videos for ext in suffixes):
            raise HTTPException(status_code=422, detail="mixed inference contains an unsupported file extension")
        image_count = sum(ext in images for ext in suffixes)
        video_count = sum(ext in videos for ext in suffixes)
        if image_count > 200:
            raise HTTPException(status_code=422, detail=f"mixed mode allows at most 200 images; received {image_count}")
        if video_count > 10:
            raise HTTPException(status_code=422, detail=f"mixed mode allows at most 10 videos; received {video_count}")

    @app.post("/api/inference-runs/upload", response_model=InferenceRunResponse, status_code=201)
    async def create_inference_run_from_upload(
        http_request: Request,
        model_version_id: str | None = Form(None),
        imported_model_id: str | None = Form(None),
        mode: str = Form(...),
        runtime: str = Form(...),
        confidence: float = Form(...),
        files: list[UploadFile] = File(...),
    ) -> InferenceRunResponse:
        if imported_model_id and runtime == "pt":
            require_operator(http_request)
        if mode not in {"image", "batch", "video", "mixed"}:
            raise HTTPException(status_code=422, detail="mode must be image, batch, video or mixed")
        if not files:
            raise HTTPException(status_code=422, detail="at least one inference file is required")
        if mode in {"image", "video"} and len(files) != 1:
            raise HTTPException(status_code=422, detail=f"{mode} mode requires exactly one file")
        allowed_extensions = VIDEO_EXTENSIONS if mode == "video" else {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
        if mode == "mixed":
            validate_mixed_inference_names([upload.filename or "" for upload in files])
            allowed_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".mp4", ".avi", ".mov", ".mkv", ".m4v"}
        filenames: list[str] = []
        for upload in files:
            filename = safe_upload_name(upload, allowed_extensions, "inference file")
            if filename.casefold() in {item.casefold() for item in filenames}:
                raise HTTPException(status_code=422, detail=f"duplicate inference filename: {filename}")
            filenames.append(filename)

        staging_dir = root / "imports" / "inference-uploads" / uuid.uuid4().hex
        try:
            sources: list[str] = []
            for upload, filename in zip(files, filenames):
                destination = staging_dir / filename
                size = await save_uploaded_file(upload, destination, enforce_limit=not (mode == "mixed" and destination.suffix.lower() in VIDEO_EXTENSIONS))
                if size == 0:
                    raise HTTPException(status_code=422, detail=f"inference file is empty: {filename}")
                sources.append(str(destination.resolve()))
            request = InferenceRunCreateRequest(
                model_version_id=model_version_id,
                imported_model_id=imported_model_id,
                mode=mode,
                runtime=runtime,
                sources=sources,
                confidence=confidence,
            )
            return create_inference_run(request, http_request)
        except Exception:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise

    @app.get("/api/inference-runs", response_model=list[InferenceRunResponse])
    def inference_runs(
        status: str | None = None,
        archived: bool = False,
        limit: int | None = Query(default=None, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        include_results: bool = Query(
            default=True,
            description="内联每次推理的完整结果。历史列表请传 false，否则几十条记录会返回上百 MB。",
        ),
    ) -> list[InferenceRunResponse]:
        return [
            _inference_response(run, include_result=include_results)
            for run in inference_repository.list(status=status, archived=archived, limit=limit, offset=offset)
        ]

    @app.get("/api/inference-runs/page")
    def inference_runs_page(
        status: str | None = Query(default=None, description="单个状态，或逗号分隔的多个状态，例如 queued,running"),
        mode: str | None = None,
        archived: bool = False,
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=10, ge=1, le=100),
    ) -> dict:
        """分页的历史列表：只取当前页的摘要，并带上总条数。

        历史页此前一次拉 200 条，小屏幕上没人看得完，而且每次刷新都要把
        整个列表重新传一遍。分页后每页 10 条，翻页只付一页的代价。
        """
        statuses = [value.strip() for value in status.split(",") if value.strip()] if status else None
        total = inference_repository.count(statuses=statuses, mode=mode, archived=archived)
        items = inference_repository.list(
            statuses=statuses,
            mode=mode,
            archived=archived,
            limit=page_size,
            offset=(page - 1) * page_size,
        )
        return {
            "items": [
                _inference_response(run, include_result=False).model_dump(mode="json")
                for run in items
            ],
            "total": total,
            "page": page,
            "page_size": page_size,
        }

    @app.get("/api/inference-runs/{run_id}", response_model=InferenceRunResponse)
    def inference_run(
        run_id: str,
        include_items: bool = Query(
            default=True,
            description="视频结果请传 false：只返回帧数/目标数和标注视频，避免下载几十 MB 的逐帧明细。",
        ),
    ) -> InferenceRunResponse:
        try:
            return _inference_response(inference_repository.get_required(run_id), include_items=include_items)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="inference run not found") from exc

    @app.get('/api/inference-runs/{run_id}/items')
    def inference_run_items(run_id: str, source_index: int = Query(ge=0),
                            offset: int = Query(default=0, ge=0), limit: int = Query(default=50, ge=1, le=100)) -> dict:
        from yolo_factory.evaluation.false_alarm import iter_result_items
        try:
            run = inference_repository.get_required(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail='inference run not found') from exc
        if run.get('mode') != 'mixed' or not run.get('result_path'):
            raise HTTPException(status_code=404, detail='混合推理结果不存在')
        result = _inference_response(run, include_items=False).result
        sources = (result or {}).get('sources') or []
        if source_index >= len(sources):
            raise HTTPException(status_code=404, detail='素材不存在')
        source = sources[source_index]
        start, total = source['item_start'], source['item_count']
        page = []
        page_bytes = 0
        try:
            for index, item in enumerate(iter_result_items(Path(run['result_path']), max_item_chars=16 * 1024 * 1024)):
                if index >= start + min(total, offset + limit):
                    break
                if index >= start + offset:
                    if item.get('source') != source.get('source'):
                        raise ValueError('mixed inference source item range is inconsistent')
                    item_bytes = len(json.dumps(item, ensure_ascii=False).encode('utf-8'))
                    if page_bytes + item_bytes > 2 * 1024 * 1024:
                        if not page:
                            raise HTTPException(status_code=413, detail='单条推理结果过大，无法分页显示')
                        break
                    page.append(item)
                    page_bytes += item_bytes
        except (OSError, ValueError, TypeError) as exc:
            raise HTTPException(status_code=409, detail='推理结果文件损坏或无法读取') from exc
        return {'source_index': source_index, 'offset': offset, 'limit': limit, 'total': total, 'items': page}

    @app.post("/api/inference-runs/{run_id}/refresh", response_model=InferenceRunResponse)
    def refresh_inference_run(run_id: str) -> InferenceRunResponse:
        try:
            run = (
                local_inference_executor.refresh(run_id)
                if hasattr(local_inference_executor, "refresh")
                else inference_repository.get_required(run_id)
            )
            return _inference_response(run, include_items=run.get("mode") not in {"video", "mixed"})
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="inference run not found") from exc

    @app.post("/api/inference-runs/{run_id}/cancel", response_model=InferenceRunResponse)
    def cancel_inference_run(run_id: str) -> InferenceRunResponse:
        try:
            if hasattr(local_inference_executor, "cancel"):
                return _inference_response(local_inference_executor.cancel(run_id))
            return _inference_response(inference_repository.update(run_id, "cancelled", progress=0, message="Cancellation requested"))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="inference run not found") from exc
        except ProcessOwnershipError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.delete("/api/inference-runs/{run_id}", status_code=204, dependencies=[Depends(require_operator)])
    def delete_inference_run(run_id: str, delete_artifacts: bool = False) -> Response:
        try:
            run = inference_repository.get_required(run_id)
            if run["status"] in {"queued", "running"}:
                raise ActiveInferenceRunDeletion("active inference runs cannot be deleted")
            if delete_artifacts:
                runs_root = (root / "inference-runs").resolve()
                if runs_root.parent != root.resolve() or runs_root.name != "inference-runs":
                    raise HTTPException(status_code=409, detail="invalid inference runs root; cannot safely delete")
                expected = runs_root / run_id
                resolved_expected = expected.resolve()
                if resolved_expected.parent != runs_root or resolved_expected.name != run_id:
                    raise HTTPException(status_code=409, detail="invalid inference run directory; cannot safely delete")
                for key in ("run_directory", "output_directory"):
                    if not run.get(key):
                        continue
                    path = Path(run[key]).resolve()
                    valid = path == resolved_expected if key == "run_directory" else path.is_relative_to(resolved_expected)
                    if not valid:
                        raise HTTPException(status_code=409, detail=f"invalid inference {key}; cannot safely delete")
                upload_root = (root / "imports" / "inference-uploads").resolve()
                if not upload_root.is_relative_to(root.resolve()) or upload_root == root.resolve():
                    raise HTTPException(status_code=409, detail="invalid inference upload root; cannot safely delete")
                source_directories = set()
                for source in run["sources"]:
                    path = Path(source).resolve()
                    if path.is_relative_to(upload_root):
                        parent = path.parent
                        if parent == upload_root or not parent.is_relative_to(upload_root):
                            raise HTTPException(status_code=409, detail="invalid inference upload directory; cannot safely delete")
                        source_directories.add(parent)
                directories = []
                if run.get("run_directory") or run.get("output_directory"):
                    directories.append(("run directory", resolved_expected))
                directories.extend(("upload directory", path) for path in sorted(source_directories))
                for label, directory in directories:
                    try:
                        shutil.rmtree(directory)
                    except FileNotFoundError:
                        continue
                    except OSError as exc:
                        raise HTTPException(status_code=500, detail=f"Failed to delete inference {label} {directory}: {exc}. Record retained; retry deletion.") from exc
            inference_repository.delete(run_id)
            return Response(status_code=204)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="inference run not found") from exc
        except ActiveInferenceRunDeletion as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/inference-runs/{run_id}/archive", response_model=InferenceRunResponse, dependencies=[Depends(require_operator)])
    def archive_inference_run(run_id: str, archived: bool = True) -> InferenceRunResponse:
        try:
            return _inference_response(inference_repository.set_archived(run_id, archived))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="inference run not found") from exc
        except ActiveInferenceRunDeletion as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/inference-runs/batch-action", dependencies=[Depends(require_operator)])
    def batch_inference_action(req: InferenceBatchActionRequest) -> dict:
        results = []
        succeeded = skipped = failed = 0
        seen = set()
        for run_id in req.ids:
            if run_id in seen:
                skipped += 1
                results.append({"id": run_id, "ok": False, "error": "duplicate id", "skipped": True})
                continue
            seen.add(run_id)
            try:
                run = inference_repository.get_required(run_id)
                if run["status"] in {"queued", "running"}:
                    raise ActiveInferenceRunDeletion("active inference run")
                if req.action == "delete":
                    delete_inference_run(run_id, delete_artifacts=True)
                else:
                    inference_repository.set_archived(run_id, req.action == "archive")
                succeeded += 1
                results.append({"id": run_id, "ok": True})
            except (KeyError, ActiveInferenceRunDeletion) as exc:
                skipped += 1
                results.append({"id": run_id, "ok": False, "error": str(exc) or "not found", "skipped": True})
            except HTTPException as exc:
                failed += 1
                results.append({"id": run_id, "ok": False, "error": str(exc.detail)})
        return {"results": results, "succeeded": succeeded, "skipped": skipped, "failed": failed}

    # -- evaluations (threshold recommendation + false-alarm test) ----------
    def threshold_manifest(model, *, split: str, max_images: int | None) -> dict:
        artifacts = model.artifacts or {}
        onnx = artifacts.get("onnx") if isinstance(artifacts.get("onnx"), dict) else {}
        onnx_path = onnx.get("path")
        if not onnx_path or not Path(onnx_path).is_file():
            raise HTTPException(
                status_code=409,
                detail="该模型还没有可用的 ONNX 制品；请先运行发布门禁（导出 ONNX），阈值推荐必须走生产推理路径。",
            )
        with session_scope(registry) as session:
            release = session.get(DatasetRelease, model.spec.dataset_release_id)
            task = session.get(Task, release.task_id) if release is not None else None
        if release is None or task is None:
            raise HTTPException(status_code=409, detail="模型关联的数据集版本或任务不存在")
        task_classes, _ = decode_task_classes(task.classes_json)
        release_dir = (root / release.release_path).resolve()
        try:
            release_dir.relative_to(root.resolve())
        except ValueError as exc:
            raise HTTPException(status_code=409, detail="数据集版本目录不在存储根目录内") from exc
        split_dir = release_dir / split / "images"
        if not split_dir.is_dir():
            split_dir = release_dir / split
        if not split_dir.is_dir():
            raise HTTPException(status_code=409, detail=f"数据集版本没有 {split} 划分目录：{split_dir}")
        if split_dir.name == "images":
            labels_dir = split_dir.parent / "labels"
        else:
            labels_dir = release_dir / split / "labels"
        if not labels_dir.is_dir():
            raise HTTPException(status_code=409, detail=f"数据集版本缺少 {split} 标签目录：{labels_dir}")
        return {
            "kind": "threshold",
            "model_version_id": model.id,
            "artifact_path": str(Path(onnx_path).resolve()),
            "task_type": model.spec.task_type,
            "split": split,
            "split_dir": str(split_dir),
            "labels_dir": str(labels_dir),
            "release_root": str(release_dir),
            "split_index_file": str(release_dir / "split-index.json"),
            "task_id": task.id,
            "model_classes": list(model.spec.selected_classes),
            "task_classes": list(task_classes),
            "class_aliases": dict(model.spec.class_aliases or {}),
            "iou": 0.5,
            "conf_floor": 0.01,
            "max_images": max_images,
        }

    def false_alarm_manifest(run: dict, req: EvaluationRunCreateRequest) -> dict:
        if run["mode"] != "video":
            raise HTTPException(status_code=422, detail="误报测试只支持视频推理记录")
        if run["status"] != "completed" or not run["result_path"]:
            raise HTTPException(status_code=409, detail="该推理记录尚未完成，没有可分析的逐帧结果")
        video_path = Path(run["sources"][0]) if run["sources"] else None
        if video_path is None or not video_path.is_file():
            raise HTTPException(status_code=409, detail="推理源视频已不存在，无法回读误报帧")
        return {
            "kind": "false_alarm",
            "source_run_id": run["id"],
            "source_result_path": str(Path(run["result_path"]).resolve()),
            "video_path": str(video_path.resolve()),
            "confidence": req.confidence,
            "consecutive": req.consecutive,
            "cooldown_seconds": req.cooldown_seconds,
            "alarm_frame_limit": req.alarm_frame_limit,
            "save_frame_limit": req.save_frame_limit,
        }

    @app.post("/api/evaluations", response_model=EvaluationRunResponse, status_code=201)
    def create_evaluation(req: EvaluationRunCreateRequest) -> EvaluationRunResponse:
        if any(run["status"] in {"queued", "running"} for run in evaluation_repository.list()):
            raise HTTPException(status_code=409, detail="another evaluation is active")
        require_compute_idle()
        if req.kind == "threshold":
            try:
                model = model_repository.get_required(req.model_version_id or "")
            except KeyError as exc:
                raise HTTPException(status_code=404, detail="model version not found") from exc
            if model.status == "archived":
                raise HTTPException(status_code=409, detail="archived models cannot be evaluated")
            manifest = threshold_manifest(model, split=req.split, max_images=req.max_images)
            config = {"split": req.split, "max_images": req.max_images, "iou": 0.5, "conf_floor": 0.01}
            model_version_id, inference_run_id = model.id, None
            dataset_release_id = model.spec.dataset_release_id
        else:
            try:
                source_run = inference_repository.get_required(req.inference_run_id or "")
            except KeyError as exc:
                raise HTTPException(status_code=404, detail="inference run not found") from exc
            manifest = false_alarm_manifest(source_run, req)
            config = {
                "confidence": req.confidence,
                "consecutive": req.consecutive,
                "cooldown_seconds": req.cooldown_seconds,
                "alarm_frame_limit": req.alarm_frame_limit,
                "save_frame_limit": req.save_frame_limit,
            }
            model_version_id, inference_run_id = None, source_run["id"]
            dataset_release_id = None

        run_id = f"evaluation-{uuid.uuid4().hex}"
        evaluation_repository.create(
            run_id=run_id,
            kind=req.kind,
            config=config,
            model_version_id=model_version_id,
            inference_run_id=inference_run_id,
            dataset_release_id=dataset_release_id,
        )
        release_warm_models()
        try:
            started = local_evaluation_executor.start(run_id, manifest)
        except ActiveHeavyOperationError as exc:
            evaluation_repository.update(run_id, "failed", progress=100, message=str(exc))
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except EvaluationExecutionError as exc:
            failed = evaluation_repository.update(run_id, "failed", progress=100, message=str(exc))
            return _evaluation_response(failed)
        except Exception as exc:
            evaluation_repository.update(run_id, "failed", progress=100, message=f"runner failed to start: {exc}")
            raise HTTPException(status_code=500, detail="evaluation runner failed to start") from exc
        return _evaluation_response(started)

    @app.get("/api/evaluations", response_model=list[EvaluationRunResponse])
    def list_evaluations(
        kind: str | None = None,
        status: str | None = None,
        model_version_id: str | None = None,
        inference_run_id: str | None = None,
        include_results: bool = Query(default=True),
        limit: int | None = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> list[EvaluationRunResponse]:
        return [
            _evaluation_response(run, include_result=include_results)
            for run in evaluation_repository.list(
                kind=kind,
                status=status,
                model_version_id=model_version_id,
                inference_run_id=inference_run_id,
                limit=limit,
                offset=offset,
            )
        ]

    @app.get("/api/evaluations/{run_id}", response_model=EvaluationRunResponse)
    def evaluation_run(run_id: str) -> EvaluationRunResponse:
        try:
            return _evaluation_response(evaluation_repository.get_required(run_id))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="evaluation run not found") from exc

    @app.get("/api/evaluations/{run_id}/errors")
    def evaluation_errors(run_id: str) -> dict:
        try:
            run = evaluation_repository.get_required(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="evaluation run not found") from exc
        if run["kind"] != "threshold":
            raise HTTPException(status_code=409, detail="只有阈值评估有逐图错例")
        if run["status"] != "completed" or not run.get("output_directory"):
            raise HTTPException(status_code=409, detail="阈值评估尚未完成")
        path = Path(run["output_directory"]) / "threshold-errors.json"
        if not path.is_file():
            raise HTTPException(status_code=409, detail="这次评估没有逐图错例（旧版本结果），请重新运行阈值评估")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=409, detail="错例文件无法读取") from exc
        images = payload.get("images") or []
        frame_ids = [image.get("frame_id") for image in images if image.get("frame_id")]
        if frame_ids:
            with session_scope(registry) as session:
                existing = {
                    row[0]
                    for row in session.execute(select(FrameAsset.id).where(FrameAsset.id.in_(frame_ids)))
                }
            # A release can outlive the frames it was built from (cleanup,
            # storage rebuild). Tell the UI which frames can still be opened so
            # it does not offer a 去标注 button that leads to a 404.
            for image in images:
                if image.get("frame_id"):
                    image["frame_available"] = image["frame_id"] in existing
        return payload

    @app.post("/api/evaluations/{run_id}/refresh", response_model=EvaluationRunResponse)
    def refresh_evaluation_run(run_id: str) -> EvaluationRunResponse:
        try:
            run = (
                local_evaluation_executor.refresh(run_id)
                if hasattr(local_evaluation_executor, "refresh")
                else evaluation_repository.get_required(run_id)
            )
            return _evaluation_response(run)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="evaluation run not found") from exc

    @app.post("/api/evaluations/{run_id}/cancel", response_model=EvaluationRunResponse)
    def cancel_evaluation_run(run_id: str) -> EvaluationRunResponse:
        try:
            if hasattr(local_evaluation_executor, "cancel"):
                return _evaluation_response(local_evaluation_executor.cancel(run_id))
            return _evaluation_response(evaluation_repository.update(run_id, "cancelled", progress=0, message="Cancellation requested"))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="evaluation run not found") from exc
        except ProcessOwnershipError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.delete("/api/evaluations/{run_id}", status_code=204, dependencies=[Depends(require_operator)])
    def delete_evaluation_run(run_id: str, delete_artifacts: bool = False) -> Response:
        try:
            run = evaluation_repository.get_required(run_id)
            output_directory = Path(run["output_directory"]).resolve() if delete_artifacts and run.get("output_directory") else None
            if output_directory is not None:
                try:
                    output_directory.relative_to(root.resolve())
                except ValueError as exc:
                    raise HTTPException(status_code=409, detail="evaluation outputs are outside storage root") from exc
            evaluation_repository.delete(run_id)
            if output_directory is not None and output_directory.is_dir():
                shutil.rmtree(output_directory)
            return Response(status_code=204)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="evaluation run not found") from exc
        except ActiveEvaluationRunDeletion as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/evaluations/{run_id}/negative-samples", response_model=NegativeSampleResponse, status_code=201)
    def create_negative_samples(run_id: str, req: NegativeSampleRequest) -> NegativeSampleResponse:
        try:
            evaluation = evaluation_repository.get_required(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="evaluation run not found") from exc
        if evaluation["kind"] != "false_alarm":
            raise HTTPException(status_code=409, detail="只有误报测试产生的误报帧可以转为负样本")
        if evaluation["status"] != "completed" or not evaluation.get("result_path"):
            raise HTTPException(status_code=409, detail="误报测试尚未完成")
        try:
            payload = json.loads(Path(evaluation["result_path"]).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=409, detail="误报测试结果无法读取") from exc
        result = payload.get("result", payload) if isinstance(payload, dict) else None
        if not isinstance(result, dict):
            raise HTTPException(status_code=409, detail="误报测试结果格式不正确")
        output_root = Path(evaluation["output_directory"]).resolve() if evaluation.get("output_directory") else None
        if output_root is None:
            raise HTTPException(status_code=409, detail="误报测试没有输出目录")
        wanted = set(req.frame_indices) if req.frame_indices else None
        saved_frames = []
        for frame in result.get("alarm_frames") or []:
            image_path = frame.get("image_path")
            if not image_path:
                continue
            if wanted is not None and int(frame.get("frame_index", -1)) not in wanted:
                continue
            path = Path(image_path).resolve()
            try:
                path.relative_to(output_root)
            except ValueError:
                continue
            if path.is_file():
                saved_frames.append({"frame_index": int(frame.get("frame_index", -1)), "path": path})
        saved_frames = saved_frames[:200]
        if not saved_frames:
            raise HTTPException(status_code=409, detail="这次误报测试没有保存可用的误报帧（可能没有报警，或保存上限为 0）")

        with session_scope(registry) as session:
            if session.get(Task, req.task_id) is None:
                raise HTTPException(status_code=404, detail="task not found")

        batch_id = f"alarm-{uuid.uuid4().hex[:12]}"
        collection_id = f"image-import-{batch_id}"
        batch_directory = root / "frame-batches" / req.task_id / batch_id
        selected_directory = batch_directory / "selected"
        selected_directory.mkdir(parents=True, exist_ok=False)
        imported: list[dict] = []
        failures: list[dict[str, str]] = []
        assets: list[VideoAsset] = []
        frames: list[FrameAsset] = []
        try:
            for index, frame in enumerate(saved_frames):
                stored_name = f"{index:05d}-frame-{frame['frame_index']:08d}.jpg"
                try:
                    with frame["path"].open("rb") as stream:
                        content = stream.read(MAX_IMAGE_BYTES + 1)
                    reason = image_validation_error(stored_name, content)
                except OSError:
                    reason = "图片文件无法读取"
                if reason:
                    failures.append({"filename": frame["path"].name, "reason": reason})
                    continue
                stored_path = selected_directory / stored_name
                stored_path.write_bytes(content)
                relative_path = stored_path.relative_to(root).as_posix()
                sha = hashlib.sha256(content).hexdigest()
                video_id = f"image-source-{uuid.uuid4().hex}"
                frame_id = f"frame-{uuid.uuid4().hex}"
                assets.append(VideoAsset(id=video_id, collection_id=collection_id, original_name=stored_name, stored_path=relative_path, sha256=sha, size_bytes=len(content)))
                frames.append(FrameAsset(
                    id=frame_id, batch_id=batch_id, video_id=video_id, stored_path=relative_path,
                    sha256=sha, timestamp_ms=0, frame_index=index, status="selected",
                    storage_key=relative_path, size_bytes=len(content),
                ))
                imported.append({"id": frame_id, "frame_index": frame["frame_index"], "stored_path": relative_path})
            if not imported:
                raise HTTPException(status_code=422, detail={"code": "image_validation_failed", "message": "所有图片校验失败，未导入任何文件", "failures": failures})
            manifest_path = batch_directory / "manifest.json"
            manifest_path.write_text(json.dumps({
                "task_id": req.task_id,
                "batch_id": batch_id,
                "source": "false-alarm-negatives",
                "evaluation_id": run_id,
                "frames": imported,
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            # Explicit flushes preserve foreign-key order in one transaction.
            with session_scope(registry) as session:
                session.add(VideoCollection(id=collection_id, task_id=req.task_id))
                session.flush()
                session.add(FrameBatch(id=batch_id, collection_id=collection_id, manifest_path=manifest_path.relative_to(root).as_posix()))
                session.add_all(assets)
                session.flush()
                session.add_all(frames)
        except Exception:
            shutil.rmtree(batch_directory, ignore_errors=True)
            raise
        annotation_synced = True
        try:
            annotation_repository.sync_selected_frames(req.task_id)
        except Exception:  # noqa: BLE001 - the batch is still valid without auto-sync
            annotation_synced = False
        return NegativeSampleResponse(
            evaluation_id=run_id,
            batch_id=batch_id,
            collection_id=collection_id,
            imported_count=len(frames),
            frame_ids=[frame.id for frame in frames],
            annotation_synced=annotation_synced,
            failures=failures,
        )

    @app.get("/api/model-versions/{model_id}/threshold-recommendation", response_model=ThresholdRecommendationResponse)
    def model_threshold_recommendation(model_id: str) -> ThresholdRecommendationResponse:
        try:
            model_repository.get_required(model_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="model version not found") from exc
        found = _latest_threshold_evaluation(evaluation_repository, model_id)
        if found is None:
            return ThresholdRecommendationResponse(
                available=False,
                reason="还没有完成的阈值推荐；请先在模型评估页运行一次。",
            )
        run, result = found["run"], found["result"]
        baseline = next(
            (
                entry
                for entry in result.get("curve") or []
                if abs(float(entry.get("threshold", -1)) - DEFAULT_INFERENCE_CONFIDENCE) < 1e-6
            ),
            None,
        )
        return ThresholdRecommendationResponse(
            available=True,
            evaluation_id=run["id"],
            split=result.get("split"),
            best=result.get("best"),
            per_class=result.get("per_class") or [],
            baseline=baseline,
            generated_at=run.get("finished_at"),
        )

    def _delivery_report(
        release_id: str,
        training_run_id: str | None,
        model_id: str | None,
        evaluation_id: str | None,
    ) -> dict:
        try:
            return build_delivery_report(
                registry,
                root,
                release_id=release_id,
                training_run_id=training_run_id,
                model_id=model_id,
                evaluation_id=evaluation_id,
            )
        except DeliveryReportError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    @app.get("/api/delivery-reports/summary")
    def delivery_report_summary(
        release_id: str = Query(min_length=1, max_length=200),
        training_run_id: str | None = Query(default=None, max_length=200),
        model_id: str | None = Query(default=None, max_length=200),
        evaluation_id: str | None = Query(default=None, max_length=200),
    ) -> dict:
        report = _delivery_report(release_id, training_run_id, model_id, evaluation_id)
        return summarize_report(report)

    @app.get("/api/delivery-reports/document")
    def delivery_report_document(
        release_id: str = Query(min_length=1, max_length=200),
        training_run_id: str | None = Query(default=None, max_length=200),
        model_id: str | None = Query(default=None, max_length=200),
        evaluation_id: str | None = Query(default=None, max_length=200),
    ) -> HTMLResponse:
        report = _delivery_report(release_id, training_run_id, model_id, evaluation_id)
        # The report is same-origin content previewed in the builder page, so it
        # opts out of the platform-wide ``X-Frame-Options: DENY`` (setdefault in
        # AuthSecurityMiddleware keeps this explicit value).
        return HTMLResponse(
            render_report_html(report),
            headers={
                "X-Frame-Options": "SAMEORIGIN",
                "Cache-Control": "no-store",
            },
        )

    @app.get("/api/delivery-reports/package")
    def delivery_report_package(
        release_id: str = Query(min_length=1, max_length=200),
        training_run_id: str | None = Query(default=None, max_length=200),
        model_id: str | None = Query(default=None, max_length=200),
        evaluation_id: str | None = Query(default=None, max_length=200),
    ) -> Response:
        report = _delivery_report(release_id, training_run_id, model_id, evaluation_id)
        try:
            payload = build_report_package(report, root)
        except DeliveryReportError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        return Response(
            content=payload,
            media_type="application/zip",
            headers={
                "Content-Disposition": content_disposition(report["filename"]),
                "Cache-Control": "no-store",
            },
        )

    @app.get("/api/artifacts")
    def artifact(path: str) -> FileResponse:
        return FileResponse(_servable_path(root, path))

    @app.post("/api/annotation-images/sync", response_model=AnnotationSyncResponse)
    def sync_annotation_images(req: AnnotationSyncRequest) -> AnnotationSyncResponse:
        try:
            synced_count, total_count = annotation_repository.sync_selected_frame_counts(req.task_id)
            return AnnotationSyncResponse(synced_count=synced_count, total_count=total_count)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="task not found") from exc
        except AnnotationSourceUnavailable as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/annotation-images", response_model=AnnotationImagePageResponse)
    def annotation_images(
        task_id: str | None = None,
        status: str | None = None,
        page: int = Query(1, ge=1),
        page_size: int = Query(30, ge=1, le=100),
    ) -> AnnotationImagePageResponse:
        items, total, status_counts = annotation_repository.list_page(
            task_id=task_id,
            status=status,
            page=page,
            page_size=page_size,
        )
        return AnnotationImagePageResponse(
            items=items,
            page=page,
            page_size=page_size,
            total=total,
            status_counts=status_counts,
        )

    @app.get("/api/annotation-quality", response_model=AnnotationQualityReportResponse)
    def annotation_quality(task_id: str) -> AnnotationQualityReportResponse:
        try:
            report = analyze_annotation_quality(registry, task_id=task_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="task not found") from exc
        return AnnotationQualityReportResponse(**report.model_dump())

    @app.get("/api/annotation-images/{frame_id}", response_model=AnnotationImageResponse)
    def annotation_image(frame_id: str) -> AnnotationImageResponse:
        try:
            return _annotation_response(annotation_repository.get_required(frame_id))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="annotation image not found") from exc

    @app.get("/api/annotation-images/{frame_id}/content")
    def annotation_image_content(frame_id: str) -> FileResponse:
        try:
            path = Path(annotation_repository.get_required(frame_id).image_path).resolve()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="annotation image not found") from exc
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="annotation image is outside storage root") from exc
        return FileResponse(path)

    @app.get("/api/annotation-images/{frame_id}/thumbnail")
    def annotation_image_thumbnail(frame_id: str) -> FileResponse:
        try:
            source_path = Path(annotation_repository.get_required(frame_id).image_path).resolve()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="annotation image not found") from exc
        try:
            source_path.relative_to(root)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="annotation image is outside storage root") from exc
        if not source_path.is_file():
            raise HTTPException(status_code=404, detail="annotation image file not found")
        return _thumbnail_response(
            root,
            source_path,
            frame_id,
            cache_group="annotations",
            size=(160, 120),
        )

    @app.post("/api/annotation-images/{frame_id}/shapes", response_model=AnnotationImageResponse, status_code=201)
    def create_annotation_shape(frame_id: str, req: AnnotationShapeMutationRequest, request: Request) -> AnnotationImageResponse:
        try:
            shape, image = annotation_repository.create_shape(frame_id, revision=req.revision, class_id=req.class_id, class_name=req.class_name, shape_type=req.shape_type, coordinates=req.coordinates, source=req.source)
            request.state.audit_shape_id = shape.id
            return _annotation_response(image)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="annotation image not found") from exc
        except AnnotationConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except InvalidAnnotationTransition as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (GeometryError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.put("/api/annotation-images/{frame_id}/shapes/{shape_id}", response_model=AnnotationImageResponse)
    def update_annotation_shape(frame_id: str, shape_id: str, req: AnnotationShapeMutationRequest) -> AnnotationImageResponse:
        try:
            return _annotation_response(annotation_repository.update_shape(frame_id, shape_id, revision=req.revision, class_id=req.class_id, class_name=req.class_name, coordinates=req.coordinates))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="annotation shape not found") from exc
        except AnnotationConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except InvalidAnnotationTransition as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (GeometryError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.delete("/api/annotation-images/{frame_id}/shapes/{shape_id}", response_model=AnnotationImageResponse)
    def delete_annotation_shape(frame_id: str, shape_id: str, revision: int) -> AnnotationImageResponse:
        try:
            return _annotation_response(annotation_repository.delete_shape(frame_id, shape_id, revision=revision))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="annotation shape not found") from exc
        except (AnnotationConflict, InvalidAnnotationTransition) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/annotation-images/{frame_id}/status", response_model=AnnotationImageResponse)
    def set_annotation_status(frame_id: str, req: AnnotationStatusRequest) -> AnnotationImageResponse:
        try:
            return _annotation_response(annotation_repository.set_status(frame_id, revision=req.revision, status=req.status))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="annotation image not found") from exc
        except (AnnotationConflict, InvalidAnnotationTransition) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/annotation-exports/native", status_code=201)
    def native_annotation_export(req: NativeAnnotationExportRequest) -> dict:
        try:
            result = export_reviewed_annotations(req.task_id, req.export_name, root, registry)
            return {
                "export_id": result.export_id,
                "extracted_root": str(result.extracted_root),
                "sample_count": result.sample_count,
                "duplicate_samples_skipped": result.duplicate_samples_skipped,
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="task not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/annotation-images/{frame_id}/sam", response_model=AnnotationImageResponse, status_code=201)
    @heavy_operation("sam")
    def suggest_annotation_with_sam(frame_id: str, req: SamSuggestionRequest) -> AnnotationImageResponse:
        if (work := competing_model_work()) is not None:
            raise HTTPException(
                status_code=409,
                detail=f"{model_work_labels[work]}运行中，模型内存已被占用，请稍后再试",
            )
        if req.model not in {"sam2_t.pt", "sam2_s.pt", "sam2_b.pt"}:
            raise HTTPException(status_code=422, detail="SAM model must be sam2_t.pt, sam2_s.pt or sam2_b.pt")
        if len(req.point) != 2 or any(value < 0 or value > 1 for value in req.point):
            raise HTTPException(status_code=422, detail="SAM point must be normalized to [0, 1]")
        try:
            image = annotation_repository.get_required(frame_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="annotation image not found") from exc
        if image.task_type != "segment":
            raise HTTPException(status_code=409, detail="SAM suggestions require a segment task")
        try:
            result, _ = local_sam_executor.run(frame_id, {"model": req.model, "image_path": image.image_path, "point": req.point})
            _, updated = annotation_repository.create_shape(frame_id, revision=req.revision, class_id=req.class_id, class_name=req.class_name, shape_type="polygon", coordinates=result["polygon"], source="sam2")
            return _annotation_response(updated)
        except SamExecutionError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except AnnotationConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except InvalidAnnotationTransition as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (GeometryError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/annotation-images/{frame_id}/sam/preview")
    @heavy_operation("sam-preview")
    def preview_annotation_with_sam(frame_id: str, req: SamPreviewRequest) -> dict:
        if (work := competing_model_work()) is not None:
            raise HTTPException(
                status_code=409,
                detail=f"{model_work_labels[work]}运行中，模型内存已被占用，请稍后再试",
            )
        if req.model not in {"sam2_t.pt", "sam2_s.pt", "sam2_b.pt"}:
            raise HTTPException(status_code=422, detail="SAM model must be sam2_t.pt, sam2_s.pt or sam2_b.pt")
        try:
            image = annotation_repository.get_required(frame_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="annotation image not found") from exc
        if image.task_type != "segment":
            raise HTTPException(status_code=409, detail="SAM previews require a segment task")
        try:
            result, _ = local_sam_executor.run(frame_id, {"model": req.model, "image_path": image.image_path, "positive_points": req.positive_points, "negative_points": req.negative_points, "simplify": req.simplify})
            return {"polygon": result["polygon"], "model": result["model"], "model_was_loaded": result.get("model_was_loaded", False)}
        except SamExecutionError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except (GeometryError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    def require_imported_pt_operator(model_source: str, request: Request) -> None:
        if model_source.strip().startswith('imported_model:'):
            model = imported_model_repository.get(model_source.strip().split(':', 1)[1])
            if model is not None and model.artifact_format == 'pt':
                require_operator(request)

    @app.post("/api/annotation-images/{frame_id}/detect", response_model=AnnotationDetectResponse)
    @heavy_operation("detect")
    def suggest_annotation_with_model(frame_id: str, req: AnnotationDetectRequest, request: Request) -> AnnotationDetectResponse:
        require_imported_pt_operator(req.model_source, request)
        try:
            image = annotation_repository.get_required(frame_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="annotation image not found") from exc
        if image.status == "reviewed":
            raise HTTPException(status_code=409, detail="reviewed images are read-only")
        if (work := competing_model_work()) is not None:
            raise HTTPException(
                status_code=409,
                detail=f"{model_work_labels[work]}运行中，模型内存已被占用，暂不能单张检测",
            )
        try:
            model = prelabel_service.resolve_model(req.model_source)
        except PrelabelError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if model.task_type != image.task_type:
            raise HTTPException(status_code=409, detail=f"模型类型 {model.task_type} 与任务类型 {image.task_type} 不一致")
        already_loaded = local_detector_executor.loaded_model_path() == model.path
        try:
            result = local_detector_executor.detect(
                image.image_path, model.path, image.task_type,
                confidence=req.confidence, iou=req.iou,
            )
        except DetectorExecutionError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        mapping = build_class_mapping(result["names"], list(image.classes), model.aliases)
        drafts = [item for detection in result["detections"] if (item := mapping.map_detection(detection)) is not None]
        try:
            created = annotation_repository.create_draft_shapes(
                frame_id, drafts, model_source=model.source,
                revision=req.revision, skip_if_confirmed=False,
            )
        except AnnotationConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return AnnotationDetectResponse(
            image=_annotation_response(annotation_repository.get_required(frame_id)),
            created=created,
            unmapped_classes=list(mapping.unmapped),
            model_was_loaded=not already_loaded,
        )

    @app.post("/api/annotation-images/{frame_id}/shapes/{shape_id}/status", response_model=AnnotationImageResponse)
    def set_annotation_shape_status(frame_id: str, shape_id: str, req: AnnotationShapeStatusRequest) -> AnnotationImageResponse:
        try:
            return _annotation_response(annotation_repository.set_shape_status(frame_id, shape_id, revision=req.revision, status=req.status))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="annotation shape not found") from exc
        except (AnnotationConflict, InvalidAnnotationTransition) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/annotation-images/{frame_id}/drafts/confirm", response_model=AnnotationImageResponse)
    def confirm_annotation_drafts(frame_id: str, req: AnnotationConfirmAllRequest) -> AnnotationImageResponse:
        try:
            return _annotation_response(annotation_repository.confirm_all_drafts(frame_id, revision=req.revision))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="annotation image not found") from exc
        except (AnnotationConflict, InvalidAnnotationTransition) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/label-models", response_model=list[LabelModelResponse])
    def list_label_models(task_id: str) -> list[LabelModelResponse]:
        try:
            return [LabelModelResponse(**item) for item in prelabel_service.list_label_models(task_id)]
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="task not found") from exc

    @app.post("/api/frame-batches/{batch_id}/prelabel")
    def start_batch_prelabel(batch_id: str, req: PrelabelStartRequest, request: Request) -> dict:
        require_imported_pt_operator(req.model_source, request)
        if (work := competing_model_work(include_prelabel=False)) is not None:
            raise HTTPException(
                status_code=409,
                detail=f"{model_work_labels[work]}运行中，模型内存已被占用，暂不能启动批量预标注",
            )
        if (active := heavy_operation_guard.active_operation) is not None:
            raise HTTPException(
                status_code=409,
                detail=f"heavy operation already active: {active}",
            )
        try:
            # The runner subprocess loads its own copy of the weights; release the
            # interactive caches first so the API container stays inside its memory cap.
            release_warm_models()
            return prelabel_service.start(
                batch_id, model_source=req.model_source,
                confidence=req.confidence, iou=req.iou, overwrite=req.overwrite,
            )
        except PrelabelError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/prelabel-runs", response_model=list[PrelabelRunResponse])
    def list_prelabel_runs(task_id: str | None = None, limit: int = 20) -> list[PrelabelRunResponse]:
        return [
            PrelabelRunResponse(
                id=run.id, job_id=run.job_id, batch_id=run.batch_id, task_id=run.task_id,
                model_source=run.model_source, model_name=run.model_name,
                confidence=run.confidence, iou=run.iou, status=run.status,
                frames_total=run.frames_total, frames_processed=run.frames_processed,
                frames_skipped=run.frames_skipped, shapes_created=run.shapes_created,
                unmapped_classes=list(run.unmapped_classes), error=run.error,
                started_at=run.started_at, finished_at=run.finished_at,
            )
            for run in prelabel_run_repository.list(task_id=task_id, limit=max(1, min(limit, 100)))
        ]

    @app.post("/api/prelabel-runs/{run_id}/cancel", status_code=204)
    def cancel_prelabel_run(run_id: str) -> Response:
        try:
            prelabel_service.cancel(run_id)
        except PrelabelError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return Response(status_code=204)

    @app.get("/api/prelabel-stats")
    def prelabel_statistics(model_source: str | None = None, task_id: str | None = None) -> dict:
        return adoption_stats(registry, model_source=model_source, task_id=task_id)

    @app.get("/api/frame-batches")
    def list_all_batches() -> list[dict]:
        with session_scope(registry) as session:
            batches = list(session.scalars(select(FrameBatch).order_by(FrameBatch.created_at.desc())))
        return [{"id": b.id, "collection_id": b.collection_id} for b in batches]

    @app.delete("/api/frame-batches/{batch_id}", status_code=204, dependencies=[Depends(require_operator)])
    def delete_frame_batch(batch_id: str, delete_artifacts: bool = False) -> Response:
        with session_scope(registry) as session:
            batch = session.get(FrameBatch, batch_id)
            if batch is None:
                raise HTTPException(status_code=404, detail="frame batch not found")
            artifact_directory = (root / batch.manifest_path).resolve().parent if delete_artifacts else None
            if artifact_directory is not None:
                try:
                    artifact_directory.relative_to(root.resolve())
                except ValueError as exc:
                    raise HTTPException(status_code=409, detail="frame batch artifacts are outside storage root") from exc
            frame_ids = list(session.scalars(select(FrameAsset.id).where(FrameAsset.batch_id == batch_id)))
            if frame_ids:
                session.execute(delete(AnnotationShapeRecord).where(AnnotationShapeRecord.frame_id.in_(frame_ids)))
                session.execute(delete(AnnotationImageRecord).where(AnnotationImageRecord.frame_id.in_(frame_ids)))
                session.execute(delete(FrameAsset).where(FrameAsset.id.in_(frame_ids)))
            session.delete(batch)
        if artifact_directory is not None and artifact_directory.is_dir():
            shutil.rmtree(artifact_directory)
        return Response(status_code=204)

    @app.delete("/api/video-collections/{collection_id}", status_code=204, dependencies=[Depends(require_operator)])
    def delete_video_collection(collection_id: str, delete_artifacts: bool = False, cascade: bool = False) -> Response:
        artifact_paths: list[Path] = []
        with session_scope(registry) as session:
            collection = session.get(VideoCollection, collection_id)
            if collection is None:
                raise HTTPException(status_code=404, detail="video collection not found")
            batches = list(session.scalars(select(FrameBatch).where(FrameBatch.collection_id == collection_id)))
            if batches and not cascade:
                batch_id = batches[0].id
                raise HTTPException(status_code=409, detail=f"video collection has frame batch {batch_id}; delete batches first")
            if cascade:
                batch_ids = [batch.id for batch in batches]
                frame_ids = list(session.scalars(select(FrameAsset.id).where(FrameAsset.batch_id.in_(batch_ids)))) if batch_ids else []
                if frame_ids:
                    session.execute(delete(AnnotationShapeRecord).where(AnnotationShapeRecord.frame_id.in_(frame_ids)))
                    session.execute(delete(AnnotationImageRecord).where(AnnotationImageRecord.frame_id.in_(frame_ids)))
                    session.execute(delete(FrameAsset).where(FrameAsset.id.in_(frame_ids)))
                if delete_artifacts:
                    artifact_paths.extend((root / batch.manifest_path).resolve().parent for batch in batches)
                if batch_ids:
                    session.execute(delete(FrameBatch).where(FrameBatch.id.in_(batch_ids)))
            assets = list(session.scalars(select(VideoAsset).where(VideoAsset.collection_id == collection_id)))
            if delete_artifacts:
                for asset in assets:
                    path = (root / asset.stored_path).resolve()
                    try:
                        path.relative_to(root.resolve())
                    except ValueError as exc:
                        raise HTTPException(status_code=409, detail="video artifacts are outside storage root") from exc
                    artifact_paths.append(path)
            for asset in assets:
                session.delete(asset)
            session.delete(collection)
        validate_artifact_paths(artifact_paths)
        remove_artifact_paths(artifact_paths)
        return Response(status_code=204)

    @app.delete("/api/dataset-releases/{release_id}", status_code=204, dependencies=[Depends(require_operator)])
    def delete_dataset_release(release_id: str, delete_artifacts: bool = False, cascade: bool = False) -> Response:
        with session_scope(registry) as session:
            release = session.get(DatasetRelease, release_id)
            if release is None:
                raise HTTPException(status_code=404, detail="dataset release not found")
            if cascade:
                training_records = list(session.scalars(select(TrainingRunRecord).where(TrainingRunRecord.dataset_release_id == release_id)))
                active_training = next((record.id for record in training_records if record.status in {"queued", "running", "evaluating", "exporting", "verifying"}), None)
                if active_training is not None:
                    raise HTTPException(status_code=409, detail=f"active training run {active_training} prevents cascade deletion")
                training_ids = [record.id for record in training_records]
                model_ids = list(session.scalars(select(ModelVersionRecord.id).where(ModelVersionRecord.dataset_release_id == release_id)))
                cascade_artifacts = []
                if delete_artifacts:
                    cascade_artifacts.extend(Path(record.run_directory).resolve() for record in training_records if record.run_directory)
                    cascade_artifacts.extend(managed_uploaded_weight_directories(session, training_records))
                    cascade_artifacts.append((root / release.release_path).resolve())
                    validate_artifact_paths(cascade_artifacts)
                artifact_paths = delete_downstream_records(session, model_ids, delete_artifacts=delete_artifacts)
                artifact_paths.extend(cascade_artifacts)
                if training_ids:
                    session.execute(delete(TrainingRunRecord).where(TrainingRunRecord.id.in_(training_ids)))
                session.delete(release)
                artifact_directory = None
            else:
                artifact_paths = []
                training_id = session.execute(select(TrainingRunRecord.id).where(TrainingRunRecord.dataset_release_id == release_id).limit(1)).scalar_one_or_none()
                if training_id is not None:
                    raise HTTPException(status_code=409, detail=f"dataset release is referenced by training run {training_id}")
                model_id = session.execute(select(ModelVersionRecord.id).where(ModelVersionRecord.dataset_release_id == release_id).limit(1)).scalar_one_or_none()
                if model_id is not None:
                    raise HTTPException(status_code=409, detail=f"dataset release is referenced by model {model_id}")
                artifact_directory = (root / release.release_path).resolve() if delete_artifacts else None
                if artifact_directory is not None:
                    try:
                        artifact_directory.relative_to(root.resolve())
                    except ValueError as exc:
                        raise HTTPException(status_code=409, detail="dataset artifacts are outside storage root") from exc
                session.delete(release)
        if cascade:
            validate_artifact_paths(artifact_paths)
            remove_artifact_paths(artifact_paths)
        if artifact_directory is not None and artifact_directory.is_dir():
            shutil.rmtree(artifact_directory)
        return Response(status_code=204)

    @app.post("/api/image-imports", status_code=201)
    async def import_images(task_id: str = Form(...), batch_id: str = Form(...), files: list[UploadFile] = File(...)) -> dict:
        with session_scope(registry) as session:
            if session.get(Task, task_id) is None:
                raise HTTPException(status_code=404, detail="task not found")
            if session.get(FrameBatch, batch_id) is not None:
                raise HTTPException(status_code=409, detail="frame batch already exists")
        if not files:
            raise HTTPException(status_code=422, detail="at least one image is required")

        collection_id = f"image-import-{batch_id}"
        batch_directory = root / "frame-batches" / task_id / batch_id
        selected_directory = batch_directory / "selected"
        selected_directory.mkdir(parents=True, exist_ok=False)
        imported: list[dict] = []
        failures: list[dict[str, str]] = []
        assets: list[VideoAsset] = []
        frames: list[FrameAsset] = []
        try:
            for index, upload in enumerate(files):
                original_name = Path(upload.filename or f"image-{index}.jpg").name
                try:
                    content = await upload.read(MAX_IMAGE_BYTES + 1)
                except OSError:
                    failures.append({"filename": original_name, "reason": "图片文件无法读取"})
                    continue
                reason = image_validation_error(original_name, content)
                if reason:
                    failures.append({"filename": original_name, "reason": reason})
                    continue
                stored_name = f"{index:05d}-{uuid.uuid4().hex[:8]}-{original_name}"
                stored_path = selected_directory / stored_name
                stored_path.write_bytes(content)
                relative_path = stored_path.relative_to(root).as_posix()
                sha256 = hashlib.sha256(content).hexdigest()
                video_id = f"image-source-{uuid.uuid4().hex}"
                frame_id = f"frame-{uuid.uuid4().hex}"
                assets.append(VideoAsset(id=video_id, collection_id=collection_id, original_name=original_name, stored_path=relative_path, sha256=sha256, size_bytes=len(content)))
                frames.append(FrameAsset(id=frame_id, batch_id=batch_id, video_id=video_id, stored_path=relative_path, sha256=sha256, timestamp_ms=0, frame_index=index, status="selected", storage_key=relative_path, size_bytes=len(content)))
                imported.append({"id": frame_id, "filename": stored_name, "stored_path": relative_path, "status": "selected", "frame_index": index})

            if not imported:
                raise HTTPException(status_code=422, detail={"code": "image_validation_failed", "message": "所有图片校验失败，未导入任何文件", "failures": failures})
            manifest_path = batch_directory / "manifest.json"
            manifest_path.write_text(json.dumps({"task_id": task_id, "batch_id": batch_id, "source": "image-upload", "frames": imported}, ensure_ascii=False, indent=2), encoding="utf-8")
            with session_scope(registry) as session:
                session.add(VideoCollection(id=collection_id, task_id=task_id))
                session.flush()
                session.add(FrameBatch(id=batch_id, collection_id=collection_id, manifest_path=manifest_path.relative_to(root).as_posix()))
                session.add_all(assets)
                session.flush()
                session.add_all(frames)
        except Exception:
            shutil.rmtree(batch_directory, ignore_errors=True)
            raise
        return {"collection_id": collection_id, "batch_id": batch_id, "imported_count": len(imported), "frames": imported, "failures": failures}

    @app.post("/api/frame-batches/{batch_id}/images", status_code=201)
    async def append_batch_images(batch_id: str, files: list[UploadFile] = File(...)) -> dict:
        lock = batch_lock(root, batch_id)
        if not lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="该批次正在生成图片或保存筛选，请完成后重试")
        try:
            return await _append_batch_images_locked(batch_id, files)
        finally:
            lock.release()

    async def _append_batch_images_locked(batch_id: str, files: list[UploadFile]) -> dict:
        with session_scope(registry) as session:
            batch = session.get(FrameBatch, batch_id)
            if batch is None:
                raise HTTPException(status_code=404, detail="batch not found")
            collection = session.get(VideoCollection, batch.collection_id)
            if collection is None:
                raise HTTPException(status_code=409, detail="batch collection not found")
            max_index = session.scalar(select(func.max(FrameAsset.frame_index)).where(FrameAsset.batch_id == batch_id))
            task_id = collection.task_id
            collection_id = collection.id
            manifest_key = batch.manifest_path
        imported: list[dict] = []
        failures: list[dict[str, str]] = []
        assets: list[VideoAsset] = []
        frames: list[FrameAsset] = []
        next_index = int(max_index if max_index is not None else -1) + 1
        stored_keys: list[str] = []
        try:
            for upload in files:
                original_name = Path(upload.filename or "image.jpg").name
                try:
                    content = await upload.read(MAX_IMAGE_BYTES + 1)
                except OSError:
                    failures.append({"filename": original_name, "reason": "图片文件无法读取"})
                    continue
                reason = image_validation_error(original_name, content)
                if reason:
                    failures.append({"filename": original_name, "reason": reason})
                    continue
                sha256 = hashlib.sha256(content).hexdigest()
                stored_name = f"{next_index:05d}-{uuid.uuid4().hex[:8]}-{original_name}"
                storage_key = f"frame-batches/{task_id}/{batch_id}/candidates/{stored_name}"
                object_storage.put_bytes(storage_key, content)
                stored_keys.append(storage_key)
                video_id = f"image-source-{uuid.uuid4().hex}"
                frame_id = f"frame-{uuid.uuid4().hex}"
                assets.append(VideoAsset(id=video_id, collection_id=collection_id, original_name=original_name, stored_path=storage_key, sha256=sha256, size_bytes=len(content)))
                frames.append(FrameAsset(id=frame_id, batch_id=batch_id, video_id=video_id, stored_path=storage_key, sha256=sha256, timestamp_ms=0, frame_index=next_index, status="candidate", storage_key=storage_key, size_bytes=len(content)))
                imported.append({"id": frame_id, "filename": stored_name, "stored_path": storage_key, "status": "candidate", "frame_index": next_index})
                next_index += 1
        except Exception:
            for storage_key in stored_keys:
                object_storage.delete(storage_key)
            raise

        if not imported:
            raise HTTPException(status_code=422, detail={"code": "image_validation_failed", "message": "所有图片校验失败，未导入任何文件", "failures": failures})

        manifest_path = (root / manifest_key).resolve()
        original_manifest = None
        manifest_saved = False
        try:
            if root.resolve() not in manifest_path.parents:
                raise HTTPException(status_code=500, detail="batch manifest is outside storage root")
            original_manifest = manifest_path.read_bytes() if manifest_path.is_file() else None
            if original_manifest is not None:
                raw_manifest = original_manifest.decode("utf-8")
                manifest = (yaml.safe_load(raw_manifest) if manifest_path.suffix.lower() in {".yaml", ".yml"} else json.loads(raw_manifest)) or {}
                if not isinstance(manifest, dict):
                    raise HTTPException(status_code=500, detail="batch manifest must be an object")
            else:
                manifest = {"task_id": task_id, "batch_id": batch_id}
            appended_images = manifest.get("appended_images")
            if not isinstance(appended_images, list):
                appended_images = []
            appended_images.extend({**item, "source": "manual-upload"} for item in imported)
            manifest["appended_images"] = appended_images
            with session_scope(registry) as session:
                session.add_all(assets)
                session.flush()
                session.add_all(frames)
                session.flush()
                if manifest.get("source") == "image-upload":
                    manifest_frames = list(session.scalars(select(FrameAsset).where(FrameAsset.batch_id == batch_id, FrameAsset.lifecycle_status == "active").order_by(FrameAsset.frame_index, FrameAsset.id)))
                    manifest["frames"] = [{"id": frame.id, "filename": Path(frame.stored_path).name, "stored_path": frame.stored_path, "status": frame.status, "frame_index": frame.frame_index} for frame in manifest_frames]
                serialized = yaml.safe_dump(manifest, allow_unicode=True, sort_keys=False) if manifest_path.suffix.lower() in {".yaml", ".yml"} else json.dumps(manifest, ensure_ascii=False, indent=2)
                manifest_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = manifest_path.with_name(f".{manifest_path.name}.{uuid.uuid4().hex}.tmp")
                try:
                    temporary.write_text(serialized, encoding="utf-8")
                    os.replace(temporary, manifest_path)
                    manifest_saved = True
                finally:
                    temporary.unlink(missing_ok=True)
        except Exception:
            for storage_key in stored_keys:
                object_storage.delete(storage_key)
            if manifest_saved:
                if original_manifest is None:
                    manifest_path.unlink(missing_ok=True)
                else:
                    manifest_path.write_bytes(original_manifest)
            raise
        return {"batch_id": batch_id, "imported_count": len(imported), "frames": imported, "failures": failures}

    def _release_root(release_id: str) -> Path:
        with session_scope(registry) as session:
            release = session.get(DatasetRelease, release_id)
            if release is None:
                raise HTTPException(status_code=404, detail="dataset release not found")
            release_root = (root / release.release_path).resolve()
        try:
            release_root.relative_to(root.resolve())
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="dataset release is outside storage root") from exc
        return release_root

    @app.get("/api/dataset-releases/{release_id}/images")
    def dataset_release_images(release_id: str) -> list[dict]:
        release_root = _release_root(release_id)
        if not release_root.is_dir():
            return []
        return [
            {"path": path.relative_to(release_root).as_posix(), "name": path.name, "size_bytes": path.stat().st_size}
            for path in sorted(release_root.rglob("*"))
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]

    @app.get("/api/dataset-releases/{release_id}/images/content")
    def dataset_release_image_content(release_id: str, path: str) -> FileResponse:
        release_root = _release_root(release_id)
        candidate = (release_root / path).resolve()
        try:
            candidate.relative_to(release_root)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="invalid dataset image path") from exc
        if not candidate.is_file():
            raise HTTPException(status_code=404, detail="dataset image not found")
        return FileResponse(candidate)

    @app.get("/api/video-assets/{video_id}/content")
    def video_content(video_id: str) -> FileResponse:
        path = registered_video_path(registry, root, video_id)
        if path is None:
            raise HTTPException(status_code=404, detail="video asset not found")
        return FileResponse(path)

    # UI-2 API Endpoints

    @app.post("/api/video-collections")
    def import_videos(req: VideoImportRequest) -> dict:
        task_config = resolve_task_config(req.task_id)
        if task_config is None:
            raise HTTPException(status_code=404, detail=f"Task config for {req.task_id} not found")

        source_path = Path(req.source_dir).resolve()
        imports_root = (root / "imports").resolve()
        try:
            source_path.relative_to(imports_root)
        except ValueError as exc:
            raise HTTPException(
                status_code=403,
                detail="source directory must be inside the storage imports directory",
            ) from exc
        if not source_path.is_dir():
            raise HTTPException(status_code=400, detail=f"Source directory does not exist: {req.source_dir}")

        job_id = job_tracker.start_background_task(
            bg_video_import,
            args={
                "task_id": req.task_id,
                "collection_id": req.collection_id,
                "source_dir": str(source_path),
                "storage_root": root,
                "registry": registry,
                "task_config": task_config,
                "job_tracker": job_tracker,
            },
            message=f"正在从目录导入视频到 {req.collection_id}"
        )
        return {"job_id": job_id}

    @app.post("/api/video-collections/upload", status_code=202)
    async def upload_videos(
        task_id: str = Form(...),
        collection_id: str = Form(...),
        extract: bool = Form(False),
        batch_id: str | None = Form(None),
        interval: float = Form(1.0),
        quality: int = Form(95),
        start_seconds: float | None = Form(None),
        end_seconds: float | None = Form(None),
        max_frames: int | None = Form(None),
        files: list[UploadFile] = File(...),
    ) -> dict:
        task_config = resolve_task_config(task_id)
        if task_config is None:
            raise HTTPException(status_code=404, detail=f"Task config for {task_id} not found")
        if extract:
            if not batch_id or not batch_id.strip():
                raise HTTPException(status_code=422, detail="batch_id is required when extraction is requested")
            error = frame_extract_param_error(
                interval=interval,
                quality=quality,
                start_seconds=start_seconds,
                end_seconds=end_seconds,
                max_frames=max_frames,
            )
            if error:
                raise HTTPException(status_code=422, detail=error)
        with session_scope(registry) as session:
            if session.get(VideoCollection, collection_id) is not None:
                raise HTTPException(status_code=409, detail=f"collection already exists: {collection_id}")
        if not files:
            raise HTTPException(status_code=422, detail="at least one video file is required")

        filenames: list[str] = []
        for upload in files:
            raw_name = upload.filename or ""
            filename = Path(raw_name.replace("\\", "/")).name
            if not filename or filename != raw_name.replace("\\", "/"):
                raise HTTPException(status_code=422, detail="video filename must not contain a path")
            if Path(filename).suffix.lower() not in VIDEO_EXTENSIONS:
                raise HTTPException(status_code=422, detail=f"unsupported video extension: {filename}")
            if filename.casefold() in {item.casefold() for item in filenames}:
                raise HTTPException(status_code=422, detail=f"duplicate video filename: {filename}")
            filenames.append(filename)

        staging_dir = root / "imports" / "video-uploads" / uuid.uuid4().hex
        staging_dir.mkdir(parents=True)
        try:
            for upload, filename in zip(files, filenames):
                destination = staging_dir / filename
                bytes_written = await save_uploaded_file(upload, destination)
                if bytes_written == 0:
                    raise HTTPException(status_code=422, detail=f"video file is empty: {filename}")
        except Exception:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise

        job_id = job_tracker.start_background_task(
            bg_video_import,
            args={
                "task_id": task_id,
                "collection_id": collection_id,
                "source_dir": str(staging_dir),
                "storage_root": root,
                "registry": registry,
                "task_config": task_config,
                "job_tracker": job_tracker,
                "cleanup_source": True,
                "extract": extract,
                "batch_id": batch_id,
                "interval": interval,
                "quality": quality,
                "start_seconds": start_seconds,
                "end_seconds": end_seconds,
                "max_frames": max_frames,
            },
            message=(
                f"正在归档并抽帧 {len(files)} 个上传视频到 {collection_id}"
                if extract
                else f"正在归档 {len(files)} 个上传视频到 {collection_id}"
            ),
        )
        return {
            "job_id": job_id,
            "uploaded_count": len(files),
            "filenames": filenames,
            "batch_id": batch_id if extract else None,
            "collection_id": collection_id,
        }

    @app.post("/api/frame-batches/{batch_id}/videos", status_code=202)
    async def append_videos_to_existing_batch(
        batch_id: str,
        interval: float = Form(1.0),
        quality: int = Form(95),
        start_seconds: float | None = Form(None),
        end_seconds: float | None = Form(None),
        max_frames: int | None = Form(None),
        files: list[UploadFile] = File(...),
    ) -> dict:
        param_error = frame_extract_param_error(
            interval=interval,
            quality=quality,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
            max_frames=max_frames,
        )
        if param_error:
            raise HTTPException(status_code=422, detail=param_error)
        with session_scope(registry) as session:
            if session.get(FrameBatch, batch_id) is None:
                raise HTTPException(status_code=404, detail="frame batch not found")
        if not files:
            raise HTTPException(status_code=422, detail="at least one video file is required")

        filenames: list[str] = []
        for upload in files:
            filename = safe_upload_name(upload, VIDEO_EXTENSIONS, "video")
            if filename.casefold() in {item.casefold() for item in filenames}:
                raise HTTPException(status_code=422, detail=f"duplicate video filename: {filename}")
            filenames.append(filename)

        staging_dir = root / "imports" / "video-uploads" / uuid.uuid4().hex
        try:
            for upload, filename in zip(files, filenames):
                destination = staging_dir / filename
                if await save_uploaded_file(upload, destination) == 0:
                    raise HTTPException(status_code=422, detail=f"video file is empty: {filename}")
        except Exception:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise

        job_id = job_tracker.start_background_task(
            bg_append_batch_videos,
            args={
                "batch_id": batch_id,
                "source_dir": str(staging_dir),
                "storage_root": root,
                "registry": registry,
                "interval": interval,
                "quality": quality,
                "start_seconds": start_seconds,
                "end_seconds": end_seconds,
                "max_frames": max_frames,
                "job_tracker": job_tracker,
            },
            message=f"正在向批次 {batch_id} 追加 {len(files)} 个视频并抽帧",
        )
        return {
            "job_id": job_id,
            "uploaded_count": len(files),
            "filenames": filenames,
        }

    @app.get("/api/jobs", response_model=list[JobStatus])
    def list_jobs(
        status: str | None = None,
        limit: int | None = Query(default=None, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> list[JobStatus]:
        return job_tracker.list_jobs(status=status, limit=limit, offset=offset)

    @app.get("/api/jobs/{job_id}", response_model=JobStatus)
    def get_job_status(job_id: str) -> JobStatus:
        job = job_tracker.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @app.post("/api/frame-batches")
    def extract_frames(req: FrameExtractRequest) -> dict:
        error = frame_extract_param_error(
            interval=req.interval,
            quality=req.quality,
            start_seconds=req.start_seconds,
            end_seconds=req.end_seconds,
            max_frames=req.max_frames,
        )
        if error:
            raise HTTPException(status_code=422, detail=error)
        # Check if collection exists and get its task_id
        with session_scope(registry) as session:
            collection = session.get(VideoCollection, req.collection_id)
            if collection is None:
                raise HTTPException(status_code=404, detail=f"Collection not found: {req.collection_id}")
            task_id = collection.task_id

        job_id = job_tracker.start_background_task(
            bg_frame_extract,
            args={
                "collection_id": req.collection_id,
                "batch_id": req.batch_id,
                "interval": req.interval,
                "quality": req.quality,
                "start_seconds": req.start_seconds,
                "end_seconds": req.end_seconds,
                "max_frames": req.max_frames,
                "storage_root": root,
                "registry": registry,
                "task_id": task_id,
                "job_tracker": job_tracker,
            },
            message=f"正在为采集批次 {req.collection_id} 抽帧"
        )
        return {"job_id": job_id}

    def _frame_filters(batch_id: str, status: str | None, search: str):
        filters = [FrameAsset.batch_id == batch_id, FrameAsset.lifecycle_status == "active"]
        if status:
            filters.append(FrameAsset.status == status)
        if search.strip():
            filters.append(func.lower(FrameAsset.stored_path).contains(search.strip().lower()))
        return filters

    @app.get("/api/frame-batches/{batch_id}/frames", response_model=FramePageResponse)
    def list_batch_frames(
        batch_id: str,
        page: int = Query(1, ge=1),
        page_size: int = Query(60, ge=1, le=120),
        status: str | None = Query(None, pattern=r"^(candidate|selected|rejected|duplicate)$"),
        search: str = Query("", max_length=200),
    ) -> FramePageResponse:
        with session_scope(registry) as session:
            if session.get(FrameBatch, batch_id) is None:
                raise HTTPException(status_code=404, detail="batch not found")
            filters = _frame_filters(batch_id, status, search)
            total = session.scalar(select(func.count()).select_from(FrameAsset).where(*filters)) or 0
            frames = list(session.scalars(select(FrameAsset).where(*filters).order_by(FrameAsset.frame_index, FrameAsset.id).offset((page - 1) * page_size).limit(page_size)))
            raw_counts = dict(session.execute(select(FrameAsset.status, func.count()).where(FrameAsset.batch_id == batch_id, FrameAsset.lifecycle_status == "active").group_by(FrameAsset.status)).all())
        return FramePageResponse(
            items=[FrameAssetSummary(
                id=f.id,
                filename=Path(f.stored_path).name,
                stored_path=f.stored_path,
                status=f.status,
                rejection_reason=f.rejection_reason,
                timestamp_ms=f.timestamp_ms,
                frame_index=f.frame_index,
                video_id=f.video_id
            ) for f in frames],
            page=page,
            page_size=page_size,
            total=total,
            status_counts=FrameStatusCounts(**{name: raw_counts.get(name, 0) for name in ("candidate", "selected", "rejected", "duplicate")}),
        )

    def _explicit_frame_ids(session, batch_id: str, selection: BulkFrameSelection) -> set[str]:
        ids = set(selection.ids)
        if not selection.names:
            return ids
        # Filenames may come from pages the client never loaded, so resolve them
        # against the batch instead of trusting the caller's id list.
        wanted = set(selection.names)
        rows = session.execute(
            select(FrameAsset.id, FrameAsset.stored_path).where(
                FrameAsset.batch_id == batch_id,
                FrameAsset.lifecycle_status == "active",
            )
        )
        ids.update(
            frame_id
            for frame_id, stored_path in rows
            if Path(stored_path).name in wanted
        )
        return ids

    def _selected_frame_ids(batch_id: str, selection: FrameTrashRequest) -> list[str]:
        with session_scope(registry) as session:
            if session.get(FrameBatch, batch_id) is None:
                raise HTTPException(status_code=404, detail="batch not found")
            if selection.mode == "explicit":
                ids = _explicit_frame_ids(session, batch_id, selection)
                filters = [FrameAsset.batch_id == batch_id, FrameAsset.lifecycle_status == "active", FrameAsset.id.in_(ids)]
            else:
                filters = _frame_filters(batch_id, selection.status, selection.search)
                if selection.excluded_ids:
                    filters.append(FrameAsset.id.not_in(selection.excluded_ids))
            return list(session.scalars(select(FrameAsset.id).where(*filters).order_by(FrameAsset.id)))

    @app.post("/api/frame-batches/{batch_id}/frames/trash")
    def trash_batch_frames(batch_id: str, req: FrameTrashRequest) -> dict:
        frame_ids = _selected_frame_ids(batch_id, req)
        if not frame_ids:
            raise HTTPException(status_code=409, detail="selection matches no active images")
        affected = recycle_bin.trash(frame_ids, request_id=req.request_id)
        return {"affected_count": affected, "retention_days": 7}

    @app.get("/api/recycle-bin/frames")
    def list_recycled_frames(
        page: int = Query(1, ge=1),
        page_size: int = Query(30, ge=1, le=120),
        batch_id: str | None = None,
        search: str = Query("", max_length=200),
    ) -> dict:
        filters = [FrameAsset.lifecycle_status == "trashed"]
        if batch_id:
            filters.append(FrameAsset.batch_id == batch_id)
        if search.strip():
            filters.append(func.lower(FrameAsset.stored_path).contains(search.strip().lower()))
        with session_scope(registry) as session:
            total = session.scalar(select(func.count()).select_from(FrameAsset).where(*filters)) or 0
            frames = list(session.scalars(select(FrameAsset).where(*filters).order_by(FrameAsset.trashed_at.desc(), FrameAsset.id).offset((page - 1) * page_size).limit(page_size)))
            items = []
            for frame in frames:
                annotation = session.get(AnnotationImageRecord, frame.id)
                items.append({
                    "id": frame.id,
                    "batch_id": frame.batch_id,
                    "filename": Path(frame.stored_path).name,
                    "stored_path": frame.stored_path,
                    "size_bytes": frame.size_bytes,
                    "has_annotation": annotation is not None,
                    "trashed_at": frame.trashed_at,
                    "purge_after": frame.purge_after,
                })
        return {"items": items, "page": page, "page_size": page_size, "total": total}

    @app.get("/api/recycle-bin/summary")
    def recycle_bin_summary() -> dict:
        result = recycle_bin.summary()
        return {"item_count": result.item_count, "total_bytes": result.total_bytes, "earliest_purge_after": result.earliest_purge_after}

    @app.post("/api/recycle-bin/frames/restore")
    def restore_recycled_frames(req: RecycleMutationRequest) -> dict:
        try:
            affected = recycle_bin.restore(req.ids, request_id=req.request_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="recycled image not found") from exc
        return {"affected_count": affected}

    @app.delete("/api/recycle-bin/frames")
    def purge_recycled_frames(req: RecyclePurgeRequest) -> dict:
        if req.confirm_count != len(set(req.ids)):
            raise HTTPException(status_code=422, detail="confirmation count does not match selected images")
        try:
            result = recycle_bin.purge(req.ids, request_id=req.request_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="recycled image not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"deleted_count": result.deleted_count, "released_bytes": result.released_bytes, "failed_keys": list(result.failed_keys)}

    @app.post("/api/recycle-bin/purge-expired")
    def purge_expired_recycled_frames() -> dict:
        result = recycle_bin.purge_expired()
        return {"deleted_count": result.deleted_count, "released_bytes": result.released_bytes, "failed_keys": list(result.failed_keys)}

    @app.get("/api/frame-batches/{batch_id}/rejected-frames/summary")
    def rejected_frames_summary(batch_id: str) -> dict:
        try:
            summary = recycle_bin.rejected_summary(batch_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="batch not found") from exc
        return {
            "count": summary.count,
            "total_bytes": summary.total_bytes,
            "skipped_annotated_count": summary.skipped_annotated_count,
            "skipped_annotated_bytes": summary.skipped_annotated_bytes,
        }

    @app.post("/api/frame-batches/{batch_id}/rejected-frames/purge")
    def purge_rejected_frames(batch_id: str, req: RejectedPurgeRequest) -> dict:
        try:
            result = recycle_bin.purge_rejected(batch_id, confirm_count=req.confirm_count, request_id=req.request_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="batch not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {
            "deleted_count": result.deleted_count,
            "released_bytes": result.released_bytes,
            "failed_keys": list(result.failed_keys),
            "skipped_annotated_count": result.skipped_annotated_count,
        }

    def _bulk_frame_selection(job_id: str, args: dict) -> None:
        batch_id = args["batch_id"]
        selection = args["selection"]
        with batch_lock(root, batch_id):
            with session_scope(registry) as session:
                task_id = session.execute(select(VideoCollection.task_id).select_from(FrameBatch).join(VideoCollection, FrameBatch.collection_id == VideoCollection.id).where(FrameBatch.id == batch_id)).scalar_one()
                if selection["mode"] == "explicit":
                    filters = [FrameAsset.batch_id == batch_id, FrameAsset.lifecycle_status == "active", FrameAsset.id.in_(selection["ids"])]
                else:
                    filters = _frame_filters(batch_id, selection.get("status"), selection.get("search", ""))
                    if selection.get("excluded_ids"):
                        filters.append(FrameAsset.id.not_in(selection["excluded_ids"]))
                frame_ids = list(session.scalars(select(FrameAsset.id).where(*filters).order_by(FrameAsset.id)))
            total = len(frame_ids)
            result = sync_selection(batch_id, root / "frame-batches" / task_id / batch_id, registry,
                                    storage_root=root, changes={frame_id: args["target_status"] for frame_id in frame_ids},
                                    lock_held=True,
                                    progress=lambda index, count: job_tracker.update_job(job_id, progress=(index / max(count, 1)) * 90) if index % 100 == 0 or index == count else None)
        job_tracker.update_job(job_id, progress=95, payload={"affected_count": total, "summary": {"candidate": result.candidate, "selected": result.selected, "rejected": result.rejected, "orphan_count": result.orphan_count}})

    @app.post("/api/frame-batches/{batch_id}/bulk-selection", status_code=202)
    def bulk_frame_selection(batch_id: str, req: BulkFrameSelectionRequest) -> dict:
        with session_scope(registry) as session:
            if session.get(FrameBatch, batch_id) is None:
                raise HTTPException(status_code=404, detail="batch not found")
            if req.selection.mode == "explicit":
                ids = _explicit_frame_ids(session, batch_id, req.selection)
                filters = [FrameAsset.batch_id == batch_id, FrameAsset.lifecycle_status == "active", FrameAsset.id.in_(ids)]
            else:
                filters = _frame_filters(batch_id, req.selection.status, req.selection.search)
                if req.selection.excluded_ids:
                    filters.append(FrameAsset.id.not_in(req.selection.excluded_ids))
            affected_count = session.scalar(select(func.count()).select_from(FrameAsset).where(*filters)) or 0
        if affected_count == 0:
            raise HTTPException(status_code=409, detail="selection matches no frames")
        job_id = job_tracker.start_background_task(_bulk_frame_selection, args={"batch_id": batch_id, "selection": req.selection.model_dump(), "target_status": req.target_status}, message=f"正在批量更新 {affected_count} 张图片")
        return {"job_id": job_id, "affected_count": affected_count}

    @app.get("/api/frame-assets/content")
    def serve_frame_content(path: str) -> FileResponse:
        return FileResponse(_servable_path(root, path))

    @app.get("/api/frame-assets/{frame_id}/thumbnail")
    def frame_asset_thumbnail(frame_id: str) -> FileResponse:
        with session_scope(registry) as session:
            frame = session.get(FrameAsset, frame_id)
            stored_path = frame.stored_path if frame is not None else None
        if not stored_path:
            raise HTTPException(status_code=404, detail="frame asset not found")
        source_path = (root / stored_path).resolve()
        try:
            source_path.relative_to(root.resolve())
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="frame asset is outside storage root") from exc
        if not source_path.is_file():
            raise HTTPException(status_code=404, detail="frame asset file not found")
        return _thumbnail_response(
            root,
            source_path,
            frame_id,
            cache_group="frames",
            size=(192, 144),
        )

    @app.get("/api/frame-batches/{batch_id}/duplicates", response_model=list[DuplicateGroupSummary])
    def get_batch_duplicates(batch_id: str, refresh: bool = False) -> list[DuplicateGroupSummary]:
        lock = batch_lock(root, batch_id)
        if not lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="该批次正在生成图片或保存筛选，请完成后重试")
        try:
            return _get_batch_duplicates_locked(batch_id, refresh)
        finally:
            lock.release()

    def _get_batch_duplicates_locked(batch_id: str, refresh: bool) -> list[DuplicateGroupSummary]:
        with session_scope(registry) as session:
            task_id = session.execute(
                select(VideoCollection.task_id)
                .select_from(FrameBatch)
                .join(VideoCollection, FrameBatch.collection_id == VideoCollection.id)
                .where(FrameBatch.id == batch_id)
            ).scalar()
            if not task_id:
                raise HTTPException(status_code=404, detail="batch not found")
            frames = session.execute(
                select(FrameAsset.id, FrameAsset.stored_path).where(
                    FrameAsset.batch_id == batch_id,
                    FrameAsset.lifecycle_status == "active",
                    FrameAsset.status.in_(("candidate", "selected")),
                )
            ).all()
        cache_path = root / "frame-batches" / task_id / batch_id / "duplicate-cache.json"
        return [DuplicateGroupSummary(**group) for group in cached_duplicate_groups(frames, root, cache_path, refresh)]

    @app.post("/api/frame-batches/{batch_id}/selection")
    def update_frame_selection(batch_id: str, req: SelectionUpdateRequest) -> dict:
        with session_scope(registry) as session:
            task_id = session.execute(
                select(VideoCollection.task_id)
                .select_from(FrameBatch)
                .join(VideoCollection, FrameBatch.collection_id == VideoCollection.id)
                .where(FrameBatch.id == batch_id)
            ).scalar()
        if not task_id:
            raise HTTPException(status_code=404, detail="batch not found")

        batch_dir = root / "frame-batches" / task_id / batch_id
        lock = batch_lock(root, batch_id)
        if not lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="该批次正在生成图片或保存筛选，请完成后重试")
        try:
            result = sync_selection(batch_id, batch_dir, registry, storage_root=root, filenames=req.selections, lock_held=True)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=f"保存筛选失败，请检查批次图片后重试：{exc}") from exc
        finally:
            lock.release()
        return {
            "candidate": result.candidate,
            "selected": result.selected,
            "rejected": result.rejected,
            "duplicate": result.duplicate,
            "orphan_count": result.orphan_count,
            "manifest_path": result.manifest_path.relative_to(root).as_posix(),
        }

    @app.post("/api/frame-batches/{batch_id}/annotation-package")
    def create_package(batch_id: str) -> dict:
        with session_scope(registry) as session:
            task_id = session.execute(
                select(VideoCollection.task_id)
                .select_from(FrameBatch)
                .join(VideoCollection, FrameBatch.collection_id == VideoCollection.id)
                .where(FrameBatch.id == batch_id)
            ).scalar()
        if not task_id:
            raise HTTPException(status_code=404, detail="batch not found")

        package_dir = root / "annotation-packages" / task_id
        package_dir.mkdir(parents=True, exist_ok=True)
        output_zip = package_dir / f"{batch_id}.zip"

        result = build_roboflow_package(task_id, batch_id, output_zip, registry)
        return {
            "sha256": result.sha256,
            "path": str(output_zip.relative_to(root).as_posix()),
            "download_url": f"/api/annotation-packages/{batch_id}/download"
        }

    @app.get("/api/annotation-packages/{batch_id}/download")
    def download_package(batch_id: str) -> FileResponse:
        with session_scope(registry) as session:
            task_id = session.execute(
                select(VideoCollection.task_id)
                .select_from(FrameBatch)
                .join(VideoCollection, FrameBatch.collection_id == VideoCollection.id)
                .where(FrameBatch.id == batch_id)
            ).scalar()
        if not task_id:
            raise HTTPException(status_code=404, detail="batch not found")

        output_zip = root / "annotation-packages" / task_id / f"{batch_id}.zip"
        if not output_zip.is_file():
            raise HTTPException(status_code=404, detail="package file not found")
        return FileResponse(output_zip, media_type="application/zip", filename=f"{batch_id}.zip")

    @app.post("/api/annotation-imports")
    def import_annotations(req: AnnotationImportRequest) -> dict:
        from yolo_factory.annotations.import_service import import_roboflow_export

        task_config = resolve_task_config(req.task_id)
        if not task_config:
            raise HTTPException(status_code=404, detail=f"task config for {req.task_id} not found")

        archive_path = require_path_within(
            Path(req.archive_path),
            root / "imports",
            "annotation archive must be inside the managed imports directory",
        )
        if not archive_path.is_file():
            raise HTTPException(status_code=404, detail="annotation archive not found")
        result = import_roboflow_export(
            archive_path,
            task_config,
            req.project,
            req.provider_version,
            root,
            registry
        )
        return {
            "import_id": result.import_id,
            "extracted_root": str(result.extracted_root.relative_to(root).as_posix()),
            "sample_count": result.sample_count
        }

    @app.post("/api/annotation-imports/upload", status_code=201)
    async def upload_annotation_import(
        task_id: str = Form(...),
        project: str = Form(...),
        provider_version: str = Form(...),
        file: UploadFile = File(...),
    ) -> dict:
        try:
            validate_path_component(project, "project")
            validate_path_component(provider_version, "provider_version")
        except UnsafePathError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        filename = safe_upload_name(file, {".zip"}, "annotation archive")
        staging_dir = root / "imports" / "annotation-uploads" / uuid.uuid4().hex
        destination = staging_dir / filename
        try:
            if await save_uploaded_file(file, destination) == 0:
                raise HTTPException(status_code=422, detail="annotation archive is empty")
            return import_annotations(
                AnnotationImportRequest(
                    task_id=task_id,
                    archive_path=str(destination.resolve()),
                    project=project,
                    provider_version=provider_version,
                )
            )
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)

    @app.post("/api/dataset-releases")
    @heavy_operation("dataset-release")
    def release_new_dataset(req: DatasetReleaseRequest, request: Request) -> dict:
        from yolo_factory.datasets.release import release_dataset
        from yolo_factory.integrations.dvc import DvcAdapter

        task_config = resolve_task_config(req.task_id)
        if not task_config:
            raise HTTPException(status_code=404, detail=f"task config for {req.task_id} not found")

        try:
            result = release_dataset(
                task_config,
                req.annotation_import_id,
                req.version,
                root,
                registry,
                DvcAdapter(root),
                display_name=req.display_name,
                split_ratios=req.split_ratios.model_dump(),
                split_seed=req.split_seed,
                split_mode=req.split_mode,
                base_release_id=req.base_release_id,
                actor_id=(request.state.auth_user.id if authentication_enabled else 'system'),
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {
            "release_id": result.release_id,
            "release_path": str(result.release_path.relative_to(root).as_posix())
        }

    register_hard_example_routes(app)
    return app
