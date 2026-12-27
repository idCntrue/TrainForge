from datetime import datetime, timezone

from sqlalchemy import BigInteger, CheckConstraint, DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(default=utc_now, nullable=False)


class Task(Base, TimestampMixin):
    __tablename__ = "tasks"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    display_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    task_type: Mapped[str] = mapped_column(String(16), nullable=False)
    annotation_format: Mapped[str] = mapped_column(String(32), nullable=False)
    classes_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_by: Mapped[str | None] = mapped_column(String(64))
    updated_by: Mapped[str | None] = mapped_column(String(64))


class TaskClassExample(Base, TimestampMixin):
    """Hand-annotated reference image that explains what a task class looks like.

    Stored separately from frame assets so it never enters the recycle bin,
    dataset releases, or training data. Rows are keyed by the class name
    (``class_key``) rather than class id so class editing cannot drift.
    """

    __tablename__ = "task_class_examples"

    id: Mapped[str] = mapped_column(String(160), primary_key=True)
    task_id: Mapped[str] = mapped_column(
        ForeignKey("tasks.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    class_key: Mapped[str] = mapped_column(String(160), nullable=False, index=True)
    storage_key: Mapped[str] = mapped_column(Text, nullable=False)
    thumb_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    caption: Mapped[str | None] = mapped_column(String(200), nullable=True)
    shapes_json: Mapped[str] = mapped_column(Text, nullable=False)
    sort_order: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(default=utc_now, nullable=False)


class VideoCollection(Base, TimestampMixin):
    __tablename__ = "video_collections"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    task_id: Mapped[str] = mapped_column(
        ForeignKey("tasks.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )


class VideoAsset(Base, TimestampMixin):
    __tablename__ = "video_assets"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    collection_id: Mapped[str] = mapped_column(
        ForeignKey("video_collections.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    original_name: Mapped[str] = mapped_column(Text, nullable=False)
    stored_path: Mapped[str] = mapped_column(Text, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)


class FrameBatch(Base, TimestampMixin):
    __tablename__ = "frame_batches"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    collection_id: Mapped[str] = mapped_column(
        ForeignKey("video_collections.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    manifest_path: Mapped[str] = mapped_column(Text, nullable=False)
    origin_type: Mapped[str | None] = mapped_column(String(32))
    origin_ref: Mapped[str | None] = mapped_column(Text)
    # Extraction settings are recorded per batch so a batch can always be
    # reproduced; NULL means the batch predates parameter recording.
    interval_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    jpeg_quality: Mapped[int | None] = mapped_column(Integer, nullable=True)
    start_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    end_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_frames: Mapped[int | None] = mapped_column(Integer, nullable=True)


class FrameAsset(Base, TimestampMixin):
    __tablename__ = "frame_assets"

    id: Mapped[str] = mapped_column(String(160), primary_key=True)
    batch_id: Mapped[str] = mapped_column(
        ForeignKey("frame_batches.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    video_id: Mapped[str] = mapped_column(
        ForeignKey("video_assets.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    stored_path: Mapped[str] = mapped_column(Text, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    timestamp_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
    frame_index: Mapped[int] = mapped_column(BigInteger, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="candidate")
    rejection_reason: Mapped[str | None] = mapped_column(String(64))
    lifecycle_status: Mapped[str] = mapped_column(String(16), nullable=False, default="active", index=True)
    pre_trash_status: Mapped[str | None] = mapped_column(String(32))
    trashed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    purge_after: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    storage_provider: Mapped[str] = mapped_column(String(16), nullable=False, default="local")
    storage_key: Mapped[str | None] = mapped_column(Text)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)


class HardExampleItem(Base, TimestampMixin):
    __tablename__ = "hard_example_items"
    __table_args__ = (
        CheckConstraint("source_type IN ('inference_feedback','threshold_error','false_alarm','low_confidence')"),
        CheckConstraint("media_type IN ('image','video')"),
        CheckConstraint("feedback_type IN ('false_positive','false_negative','wrong_class','low_confidence','other')"),
        CheckConstraint("status IN ('pending','imported','linked','ignored')"),
        Index('ix_hard_examples_task_status', 'task_id', 'status'),
        Index('ix_hard_examples_source_status', 'source_type', 'status'),
        Index('ix_hard_examples_hash_task_type_status', 'image_sha256', 'task_id', 'feedback_type', 'status'),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    task_id: Mapped[str | None] = mapped_column(String(128))
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    source_ref_json: Mapped[str] = mapped_column(Text, nullable=False)
    media_type: Mapped[str] = mapped_column(String(16), nullable=False)
    source_path: Mapped[str] = mapped_column(Text, nullable=False)
    frame_index: Mapped[int | None] = mapped_column(BigInteger)
    image_sha256: Mapped[str | None] = mapped_column(String(64))
    class_name: Mapped[str | None] = mapped_column(String(160))
    feedback_type: Mapped[str] = mapped_column(String(32), nullable=False)
    note: Mapped[str | None] = mapped_column(String(500))
    status: Mapped[str] = mapped_column(String(16), nullable=False, default='pending')
    dismiss_reason: Mapped[str | None] = mapped_column(String(500))
    target_batch_id: Mapped[str | None] = mapped_column(String(128))
    target_frame_id: Mapped[str | None] = mapped_column(String(160))
    created_by: Mapped[str | None] = mapped_column(String(64))
    updated_by: Mapped[str | None] = mapped_column(String(64))
    updated_at: Mapped[datetime] = mapped_column(default=utc_now, onupdate=utc_now, nullable=False)


class AnnotationImageRecord(Base, TimestampMixin):
    __tablename__ = "annotation_images"

    frame_id: Mapped[str] = mapped_column(ForeignKey("frame_assets.id", ondelete="RESTRICT"), primary_key=True)
    task_id: Mapped[str] = mapped_column(ForeignKey("tasks.id", ondelete="RESTRICT"), nullable=False, index=True)
    image_path: Mapped[str] = mapped_column(Text, nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="pending", index=True)
    revision: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    updated_at: Mapped[datetime] = mapped_column(default=utc_now, onupdate=utc_now, nullable=False)


class AnnotationShapeRecord(Base, TimestampMixin):
    __tablename__ = "annotation_shapes"

    id: Mapped[str] = mapped_column(String(160), primary_key=True)
    frame_id: Mapped[str] = mapped_column(ForeignKey("annotation_images.frame_id", ondelete="CASCADE"), nullable=False, index=True)
    class_id: Mapped[int] = mapped_column(Integer, nullable=False)
    class_name: Mapped[str] = mapped_column(String(160), nullable=False)
    shape_type: Mapped[str] = mapped_column(String(16), nullable=False)
    coordinates_json: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[str] = mapped_column(String(16), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="confirmed", index=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_source: Mapped[str | None] = mapped_column(String(200), nullable=True, index=True)
    prelabel_job_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(default=utc_now, onupdate=utc_now, nullable=False)


class PrelabelRunRecord(Base):
    __tablename__ = "prelabel_runs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    job_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    batch_id: Mapped[str | None] = mapped_column(String(160), nullable=True, index=True)
    task_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    model_source: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    model_name: Mapped[str] = mapped_column(String(200), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    iou: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, index=True)
    frames_total: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    frames_processed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    frames_skipped: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    shapes_created: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    unmapped_classes_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(default=utc_now, onupdate=utc_now, nullable=False)


class AnnotationExport(Base, TimestampMixin):
    __tablename__ = "annotation_exports"

    id: Mapped[str] = mapped_column(String(160), primary_key=True)
    task_id: Mapped[str] = mapped_column(
        ForeignKey("tasks.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    provider_project: Mapped[str] = mapped_column(String(160), nullable=False)
    provider_version: Mapped[str] = mapped_column(String(64), nullable=False)
    zip_path: Mapped[str] = mapped_column(Text, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)


class DatasetRelease(Base, TimestampMixin):
    __tablename__ = "dataset_releases"

    id: Mapped[str] = mapped_column(String(160), primary_key=True)
    task_id: Mapped[str] = mapped_column(
        ForeignKey("tasks.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    annotation_export_id: Mapped[str] = mapped_column(
        ForeignKey("annotation_exports.id", ondelete="RESTRICT"),
        nullable=False,
    )
    version: Mapped[str] = mapped_column(String(32), nullable=False)
    display_name: Mapped[str | None] = mapped_column(String(200))
    release_path: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    created_by: Mapped[str | None] = mapped_column(String(64))
    updated_by: Mapped[str | None] = mapped_column(String(64))
    published_by: Mapped[str | None] = mapped_column(String(64))


class TrainingRunRecord(Base, TimestampMixin):
    __tablename__ = "training_runs"

    id: Mapped[str] = mapped_column(String(160), primary_key=True)
    created_by: Mapped[str | None] = mapped_column(String(64))
    updated_by: Mapped[str | None] = mapped_column(String(64))
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    task_type: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    dataset_release_id: Mapped[str] = mapped_column(
        ForeignKey("dataset_releases.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    base_model: Mapped[str] = mapped_column(String(200), nullable=False)
    config_json: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    progress: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    phase: Mapped[str] = mapped_column(String(32), nullable=False, default="queued")
    message: Mapped[str] = mapped_column(Text, nullable=False, default="Queued")
    pid: Mapped[int | None] = mapped_column(Integer)
    run_directory: Mapped[str | None] = mapped_column(Text)
    note: Mapped[str | None] = mapped_column(Text)
    heartbeat_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]
    exit_code: Mapped[int | None] = mapped_column(Integer)
    cancel_requested_at: Mapped[datetime | None]
    updated_at: Mapped[datetime] = mapped_column(
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )


class ModelVersionRecord(Base, TimestampMixin):
    __tablename__ = "model_versions"
    __table_args__ = (
        UniqueConstraint("name", "version", name="uq_model_versions_name_version"),
        Index("ix_model_versions_training_run_id", "training_run_id"),
    )

    id: Mapped[str] = mapped_column(String(160), primary_key=True)
    created_by: Mapped[str | None] = mapped_column(String(64))
    updated_by: Mapped[str | None] = mapped_column(String(64))
    published_by: Mapped[str | None] = mapped_column(String(64))
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    version: Mapped[str] = mapped_column(String(64), nullable=False)
    task_type: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    training_run_id: Mapped[str] = mapped_column(ForeignKey("training_runs.id", ondelete="RESTRICT"), nullable=False)
    dataset_release_id: Mapped[str] = mapped_column(ForeignKey("dataset_releases.id", ondelete="RESTRICT"), nullable=False)
    config_json: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True, default="candidate")
    gates_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    gate_report_path: Mapped[str | None] = mapped_column(Text)
    published_at: Mapped[datetime | None]
    archived_at: Mapped[datetime | None]
    updated_at: Mapped[datetime] = mapped_column(default=utc_now, onupdate=utc_now, nullable=False)


class ImportedModelRecord(Base, TimestampMixin):
    __tablename__ = "imported_models"

    id: Mapped[str] = mapped_column(String(160), primary_key=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    task_type: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    format: Mapped[str] = mapped_column(String(16), nullable=False)
    original_name: Mapped[str] = mapped_column(Text, nullable=False)
    artifact_path: Mapped[str] = mapped_column(Text, nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True, default="ready")
    class_names_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    updated_at: Mapped[datetime] = mapped_column(default=utc_now, onupdate=utc_now, nullable=False)


class InferenceRunRecord(Base, TimestampMixin):
    __tablename__ = "inference_runs"
    __table_args__ = (
        CheckConstraint(
            "(model_version_id IS NOT NULL AND imported_model_id IS NULL) OR "
            "(model_version_id IS NULL AND imported_model_id IS NOT NULL)",
            name="ck_inference_runs_single_model_source",
        ),
    )

    id: Mapped[str] = mapped_column(String(160), primary_key=True)
    created_by: Mapped[str | None] = mapped_column(String(64))
    updated_by: Mapped[str | None] = mapped_column(String(64))
    model_version_id: Mapped[str | None] = mapped_column(ForeignKey("model_versions.id", ondelete="RESTRICT"), index=True)
    imported_model_id: Mapped[str | None] = mapped_column(ForeignKey("imported_models.id", ondelete="RESTRICT"), index=True)
    mode: Mapped[str] = mapped_column(String(16), nullable=False)
    runtime: Mapped[str] = mapped_column(String(16), nullable=False)
    config_json: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    progress: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    output_directory: Mapped[str | None] = mapped_column(Text)
    result_path: Mapped[str | None] = mapped_column(Text)
    finished_at: Mapped[datetime | None]
    archived_at: Mapped[datetime | None]
    updated_at: Mapped[datetime] = mapped_column(default=utc_now, onupdate=utc_now, nullable=False)


class EvaluationRunRecord(Base, TimestampMixin):
    """A threshold-recommendation or false-alarm analysis job.

    Kept as plain string references instead of foreign keys: an evaluation is
    evidence produced at a point in time, and deleting the model or the source
    inference run must not invalidate or block that evidence.
    """

    __tablename__ = "evaluation_runs"

    id: Mapped[str] = mapped_column(String(160), primary_key=True)
    kind: Mapped[str] = mapped_column(String(24), nullable=False, index=True)
    model_version_id: Mapped[str | None] = mapped_column(String(160), index=True)
    inference_run_id: Mapped[str | None] = mapped_column(String(160), index=True)
    dataset_release_id: Mapped[str | None] = mapped_column(String(160))
    config_json: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    progress: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    run_directory: Mapped[str | None] = mapped_column(Text)
    output_directory: Mapped[str | None] = mapped_column(Text)
    result_path: Mapped[str | None] = mapped_column(Text)
    pid: Mapped[int | None] = mapped_column(Integer)
    finished_at: Mapped[datetime | None]
    updated_at: Mapped[datetime] = mapped_column(default=utc_now, onupdate=utc_now, nullable=False)


class BackgroundJobRecord(Base, TimestampMixin):
    __tablename__ = "background_jobs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False, index=True)
    progress: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    payload_json: Mapped[str | None] = mapped_column(Text)
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    updated_at: Mapped[datetime] = mapped_column(default=utc_now, onupdate=utc_now, nullable=False)


class HeavyOperationLeaseRecord(Base):
    __tablename__ = "heavy_operation_leases"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    operation: Mapped[str] = mapped_column(String(128), nullable=False)
    owner_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    acquired_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    heartbeat_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)


class DatabaseBackupRecord(Base, TimestampMixin):
    __tablename__ = "database_backups"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    relative_path: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    integrity_check: Mapped[str] = mapped_column(String(32), nullable=False)
