from datetime import datetime
from typing import Any, List, Optional, Dict, Literal
from pydantic import BaseModel, Field, field_validator, model_validator

from yolo_factory.common.defaults import DEFAULT_INFERENCE_CONFIDENCE
from yolo_factory.common.path_safety import SAFE_COMPONENT_RULE


class DashboardSummary(BaseModel):
    tasks: int
    video_collections: int
    video_assets: int
    frame_batches: int
    annotation_exports: int
    dataset_releases: int


class DiskUsage(BaseModel):
    total: int
    used: int
    free: int


class GpuInfo(BaseModel):
    available: bool
    device: Optional[str] = None
    memory_bytes: Optional[int] = None
    cuda_version: Optional[str] = None


class VersionInfo(BaseModel):
    python: str
    torch: Optional[str] = None
    ultralytics: Optional[str] = None
    cuda: Optional[str] = None


class ActiveJobs(BaseModel):
    training: int
    inference: int


class DatabaseInfo(BaseModel):
    path: str
    size_bytes: int


class SystemStatusResponse(BaseModel):
    status: str
    storage_root: str
    disk: DiskUsage
    gpu: GpuInfo
    versions: VersionInfo
    active_jobs: ActiveJobs
    database: DatabaseInfo


class TaskSummary(BaseModel):
    id: str
    display_name: str | None = None
    task_type: str
    annotation_format: str
    classes: List[str]
    class_display_names: Dict[str, str] = Field(default_factory=dict)
    created_at: datetime


class TaskReleaseBrief(BaseModel):
    id: str
    version: str
    display_name: Optional[str] = None
    status: str
    created_at: datetime


class TaskUsage(BaseModel):
    """Per-task roll-up for the task console.

    Every number comes from SQL aggregates over the registry; nothing here is
    estimated from file listings. Annotation counts only include images whose
    frame is still active, matching the annotation workspace.
    """

    image_total: int = 0
    image_pending: int = 0
    image_annotated: int = 0
    image_reviewed: int = 0
    class_shape_counts: Dict[str, int] = Field(default_factory=dict)
    collections: int = 0
    video_assets: int = 0
    video_bytes: int = 0
    dataset_releases: int = 0
    latest_release_at: Optional[datetime] = None
    recent_releases: List[TaskReleaseBrief] = Field(default_factory=list)
    training_runs: int = 0
    active_training_runs: int = 0
    latest_training_at: Optional[datetime] = None
    models: int = 0
    published_models: int = 0
    latest_model_at: Optional[datetime] = None
    inference_runs: int = 0
    latest_inference_at: Optional[datetime] = None
    last_activity_at: Optional[datetime] = None


class TaskOverview(TaskSummary):
    usage: TaskUsage


class TaskCreateRequest(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$", max_length=128)
    display_name: str | None = Field(default=None, max_length=200)
    task_type: str = Field(pattern=r"^(detect|segment)$")
    classes: List[str] = Field(min_length=1)
    class_display_names: Dict[str, str] = Field(default_factory=dict)

    @field_validator("display_name")
    @classmethod
    def normalize_display_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None

    @model_validator(mode="after")
    def validate_classes(self) -> "TaskCreateRequest":
        normalized = [name.strip() for name in self.classes]
        if any(not name for name in normalized):
            raise ValueError("class names must not be blank")
        if len(set(normalized)) != len(normalized):
            raise ValueError("class names must be unique")
        unknown = set(self.class_display_names) - set(normalized)
        if unknown:
            raise ValueError("class display names must target declared classes")
        self.class_display_names = {
            key: value.strip() for key, value in self.class_display_names.items() if value.strip()
        }
        self.classes = normalized
        return self


class AppendedTaskClass(BaseModel):
    name: str
    display_name: str | None = None


class TaskUpdateRequest(BaseModel):
    append_classes: list[AppendedTaskClass] = Field(default_factory=list)
    task_type: str | None = Field(default=None, pattern=r"^(detect|segment)$")
    # None means "leave unchanged"; an empty string clears the task name and the
    # UI falls back to the task id.
    display_name: str | None = Field(default=None, max_length=200)
    # None means "leave unchanged"; an empty object clears every class name.
    class_display_names: Dict[str, str] | None = None

    @field_validator("display_name")
    @classmethod
    def strip_display_name(cls, value: str | None) -> str | None:
        return value.strip() if value is not None else None

    @model_validator(mode="after")
    def normalize_display_names(self) -> "TaskUpdateRequest":
        if self.class_display_names is not None:
            self.class_display_names = {
                key: value.strip() for key, value in self.class_display_names.items() if value.strip()
            }
        return self


class VideoCollectionSummary(BaseModel):
    id: str
    task_id: str
    asset_count: int
    total_size_bytes: int
    created_at: datetime


class VideoCollectionOverview(VideoCollectionSummary):
    """A material batch plus what already came out of it.

    The import page needs to answer "where is this batch in the pipeline"
    without the browser loading every frame of every batch.
    """

    video_count: int = 0
    image_count: int = 0
    frame_batches: int = 0
    latest_batch_id: Optional[str] = None
    latest_batch_at: Optional[datetime] = None
    frame_total: int = 0
    frame_selected: int = 0
    frame_rejected: int = 0
    frame_candidate: int = 0
    # A representative extracted image, so the list can show what the batch
    # actually contains instead of asking people to read identifiers.
    preview_frame_id: Optional[str] = None
    # Up to three original filenames, for recognition and local search.
    asset_names: List[str] = Field(default_factory=list)
    annotation_total: int = 0
    annotation_pending: int = 0
    annotation_annotated: int = 0
    annotation_reviewed: int = 0



class VideoCollectionOverviewPage(BaseModel):
    items: List[VideoCollectionOverview]
    total: int
    page: int
    page_size: int
    stage_counts: dict[str, int]


class VideoCollectionAssetSummary(BaseModel):
    id: str
    original_name: str
    size_bytes: int
    kind: Literal["video", "image"]
    preview_frame_id: Optional[str] = None


class FrameBatchBrief(BaseModel):
    id: str
    created_at: datetime
    frame_total: int = 0
    frame_selected: int = 0
    frame_rejected: int = 0
    frame_candidate: int = 0
    interval_seconds: Optional[float] = None
    jpeg_quality: Optional[int] = None
    start_seconds: Optional[float] = None
    end_seconds: Optional[float] = None
    max_frames: Optional[int] = None


class VideoCollectionContents(BaseModel):
    """Everything the batch drawer shows, in one request."""

    collection: VideoCollectionOverview
    assets: List[VideoCollectionAssetSummary] = Field(default_factory=list)
    asset_total: int = 0
    asset_page: int = 1
    asset_page_size: int = 24
    batches: List[FrameBatchBrief] = Field(default_factory=list)
    preview_frame_ids: List[str] = Field(default_factory=list)


class DatasetReleaseSummary(BaseModel):
    id: str
    display_name: str
    task_id: str
    annotation_export_id: str
    version: str
    status: str
    release_path: str
    requested_ratios: Optional[Dict[str, int]] = None
    actual_ratios: Dict[str, float] = Field(default_factory=dict)
    split_counts: Dict[str, int] = Field(default_factory=dict)
    sample_count: Optional[int] = None
    split_seed: Optional[int] = None
    grouping_strategy: Optional[str] = None
    created_at: datetime


class DatasetReconciliationFindingResponse(BaseModel):
    key: str
    release_id: Optional[str] = None
    release_path: str
    task_id: Optional[str] = None
    version: Optional[str] = None
    database_exists: bool
    directory_exists: bool
    manifest_valid: bool
    checksums_valid: bool
    status: str
    message: str
    allowed_actions: List[str] = Field(default_factory=list)


class DatasetReconciliationRegisterRequest(BaseModel):
    release_path: str = Field(min_length=1, max_length=1024)


class VideoImportRequest(BaseModel):
    task_id: str
    collection_id: str
    source_dir: str


class FrameExtractRequest(BaseModel):
    collection_id: str
    batch_id: str
    interval: float = 1.0
    quality: int = 95
    start_seconds: Optional[float] = None
    end_seconds: Optional[float] = None
    max_frames: Optional[int] = None


class FrameAssetSummary(BaseModel):
    id: str
    filename: str
    stored_path: str
    status: str
    rejection_reason: Optional[str] = None
    timestamp_ms: int
    frame_index: int
    video_id: str


class FrameStatusCounts(BaseModel):
    candidate: int = 0
    selected: int = 0
    rejected: int = 0
    duplicate: int = 0


class FramePageResponse(BaseModel):
    items: List[FrameAssetSummary]
    page: int
    page_size: int
    total: int
    status_counts: FrameStatusCounts


class BulkFrameSelection(BaseModel):
    mode: Literal["explicit", "all_matching"]
    ids: List[str] = Field(default_factory=list)
    # Filenames let the client select rows it never saw (other pages of the same
    # batch) without having to page through the whole list to collect ids.
    names: List[str] = Field(default_factory=list, max_length=50_000)
    status: Optional[Literal["candidate", "selected", "rejected", "duplicate"]] = None
    search: str = ""
    excluded_ids: List[str] = Field(default_factory=list)


class BulkFrameSelectionRequest(BaseModel):
    selection: BulkFrameSelection
    target_status: str = Field(pattern=r"^(candidate|selected|rejected/(blur|no-target|privacy|duplicate|other))$")


class FrameTrashRequest(BulkFrameSelection):
    request_id: str = Field(min_length=8, max_length=128)


class RecycleMutationRequest(BaseModel):
    ids: List[str] = Field(min_length=1)
    request_id: str = Field(min_length=8, max_length=128)


class RecyclePurgeRequest(RecycleMutationRequest):
    confirm_count: int = Field(ge=1)


class RejectedPurgeRequest(BaseModel):
    confirm_count: int = Field(ge=1)
    request_id: str | None = Field(default=None, min_length=8, max_length=128)


class TaskClassExampleFromAnnotationRequest(BaseModel):
    frame_id: str
    class_key: str
    shape_ids: list[str] | None = None
    caption: str


class TaskClassExampleFromDatasetRequest(BaseModel):
    release_id: str
    image_path: str
    class_key: str
    shapes_json: str | list
    caption: str | None = None


class TaskClassExampleReplaceFromDatasetRequest(BaseModel):
    release_id: str
    image_path: str
    shapes_json: str | list | None = None
    caption: str | None = None
    sort_order: int | None = None


class TaskClassExampleResponse(BaseModel):
    id: str
    task_id: str
    class_key: str
    caption: str | None = None
    shapes: List[Dict[str, Any]]
    sort_order: int
    created_at: datetime
    thumbnail_url: str
    image_url: str


class DuplicateGroupSummary(BaseModel):
    canonical: str
    duplicates: List[str]
    canonical_frame_id: str | None = None
    duplicate_frame_ids: List[str] = Field(default_factory=list)


class SelectionUpdateRequest(BaseModel):
    selections: Dict[str, str]  # filename -> status (e.g. "selected", "rejected/blur")


class AnnotationImportRequest(BaseModel):
    task_id: str
    archive_path: str
    project: str = Field(min_length=1, max_length=64, pattern=SAFE_COMPONENT_RULE)
    provider_version: str = Field(min_length=1, max_length=64, pattern=SAFE_COMPONENT_RULE)


class SplitRatiosRequest(BaseModel):
    train: int = Field(ge=0, le=100)
    val: int = Field(ge=0, le=100)
    test: int = Field(ge=0, le=100)

    @model_validator(mode="after")
    def validate_total(self) -> "SplitRatiosRequest":
        if self.train + self.val + self.test != 100:
            raise ValueError("split ratios must total 100")
        return self


class DatasetReleaseRequest(BaseModel):
    task_id: str
    annotation_import_id: str
    display_name: str = Field(min_length=1, max_length=200)
    version: str
    split_ratios: SplitRatiosRequest = Field(default_factory=lambda: SplitRatiosRequest(train=70, val=20, test=10))
    split_seed: int = 42
    split_mode: Literal["baseline", "incremental_train_only"] = "baseline"
    base_release_id: Optional[str] = None

    @model_validator(mode="after")
    def normalize_display_name(self) -> "DatasetReleaseRequest":
        self.display_name = self.display_name.strip()
        if not self.display_name:
            raise ValueError("dataset display name must not be blank")
        if self.split_mode == "incremental_train_only" and not self.base_release_id:
            raise ValueError("base_release_id is required for incremental_train_only")
        if self.split_mode == "baseline":
            self.base_release_id = None
        return self


class TrainingAugmentationOptions(BaseModel):
    mosaic: float = Field(default=1.0, ge=0.0, le=1.0)
    mixup: float = Field(default=0.0, ge=0.0, le=1.0)
    copy_paste: float = Field(default=0.0, ge=0.0, le=1.0)
    degrees: float = Field(default=0.0, ge=0.0, le=45.0)
    translate: float = Field(default=0.1, ge=0.0, le=0.5)
    scale: float = Field(default=0.5, ge=0.0, le=0.9)
    fliplr: float = Field(default=0.5, ge=0.0, le=1.0)
    hsv_h: float = Field(default=0.015, ge=0.0, le=0.1)
    hsv_s: float = Field(default=0.7, ge=0.0, le=1.0)
    hsv_v: float = Field(default=0.4, ge=0.0, le=1.0)


class TrainingRunCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    task_type: str
    dataset_release_id: str = Field(min_length=1, max_length=160)
    base_model: str = Field(default="", max_length=200)
    base_weight_source: Literal["official", "history_run", "model_version", "upload"] | None = None
    base_weight_ref: str | None = Field(default=None, max_length=160)
    weight_mapping_confirmed: bool = False
    epochs: int = Field(default=100, ge=1, le=10_000)
    batch: int = Field(default=1, ge=1, le=1024)
    image_size: int = Field(default=320, ge=32, le=4096, multiple_of=32)
    device: str = Field(default="cpu", min_length=1, max_length=64)
    selected_classes: list[str] = Field(default_factory=list)
    class_aliases: dict[str, str] = Field(default_factory=dict)
    preset_id: str = Field(default="custom", pattern="^(custom|smoke|cpu-balanced|gpu-quality)$")
    patience: int = Field(default=20, ge=0, le=10_000)
    optimizer: str = Field(default="auto", pattern="^(auto|SGD|Adam|AdamW)$")
    close_mosaic: int = Field(default=10, ge=0, le=10_000)
    augment_profile: str = Field(default="standard", pattern="^(conservative|standard)$")
    augmentation: TrainingAugmentationOptions = Field(default_factory=TrainingAugmentationOptions)
    lr0: float | None = Field(default=None, gt=0.0, le=1.0)
    seed: int = Field(default=42, ge=0, le=4_294_967_295)
    deterministic: bool = True

    @model_validator(mode="after")
    def validate_training_strategy(self) -> "TrainingRunCreateRequest":
        if not self.base_model.strip() and self.base_weight_source not in {"history_run", "model_version"}:
            raise ValueError("base_model is required")
        if self.base_weight_source in {"history_run", "model_version"} and not self.base_weight_ref:
            raise ValueError("base_weight_ref is required for historical weights")
        if "close_mosaic" in self.model_fields_set and self.close_mosaic > self.epochs:
            raise ValueError("close_mosaic must not exceed epochs")
        if self.lr0 is not None and self.optimizer == "auto":
            raise ValueError("lr0 requires an explicit optimizer; auto overrides lr0")
        return self


class WeightMappingCheckRequest(BaseModel):
    dataset_release_id: str = Field(min_length=1, max_length=160)
    selected_classes: list[str] = Field(default_factory=list)
    class_aliases: dict[str, str] = Field(default_factory=dict)
    base_weight_source: Literal["official", "history_run", "model_version", "upload"]
    base_weight_ref: str | None = Field(default=None, max_length=160)


class TrainingRetryRequest(BaseModel):
    strategy: str = Field(pattern="^safe$")
    request_id: str = Field(min_length=8, max_length=128)


class TrainingResumeRequest(BaseModel):
    """Continue an interrupted run from its last.pt instead of restarting."""

    request_id: str = Field(min_length=8, max_length=128)


class TrainingRunNoteRequest(BaseModel):
    """Operator's remark on a run; an empty or null value clears it."""

    note: str | None = Field(default=None, max_length=2000)

    @field_validator("note")
    @classmethod
    def normalize_note(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None


class TrainingRunResponse(BaseModel):
    id: str
    name: str
    task_type: str
    dataset_release_id: str
    base_model: str
    epochs: int
    batch: int
    image_size: int
    device: str
    status: str
    progress: float
    phase: str
    message: str
    pid: int | None
    run_directory: str | None
    created_at: datetime
    updated_at: datetime
    finished_at: datetime | None
    exit_code: int | None
    selected_classes: list[str]
    class_aliases: dict[str, str]
    epoch: int | None
    total_epochs: int | None
    metrics: dict[str, float | None]
    artifacts: dict[str, str | None]
    source_run_id: str | None = None
    execution_mode: str = "train"
    retry_strategy: str | None = None
    preset_id: str = "custom"
    patience: int = 20
    optimizer: str = "auto"
    close_mosaic: int = 10
    augment_profile: str = "standard"
    augmentation: dict[str, float] = Field(default_factory=dict)
    lr0: float | None = None
    # None marks a run recorded before seed/deterministic were stored; it used
    # ultralytics' defaults rather than the current API defaults.
    seed: int | None = None
    deterministic: bool | None = None
    note: str | None = None
    # True only when a surviving checkpoint lets POST /resume continue this run.
    can_resume: bool = False
    warnings: list[str] = Field(default_factory=list)


class TrainingRunStatusCounts(BaseModel):
    all: int
    active: int
    done: int
    problem: int
    training: int
    queued: int


class TrainingRunPage(BaseModel):
    items: list[TrainingRunResponse]
    total: int
    limit: int
    offset: int
    counts: TrainingRunStatusCounts
    latest_completed: TrainingRunResponse | None = None


class TrainingRunWatchItem(BaseModel):
    """Minimal run state for the shell's completion notifier.

    The browser polls this every 20–60 seconds while training runs. Sending the
    full TrainingRunResponse (config, artifacts, aliases, ~40 fields) would make
    a routine poll needlessly heavy, so only the fields the notification text
    and its next-step buttons need are included.
    """

    id: str
    name: str
    task_type: str
    status: str
    progress: float
    message: str
    finished_at: datetime | None
    updated_at: datetime
    epoch: int | None = None
    total_epochs: int | None = None
    metrics: dict[str, float | None] = Field(default_factory=dict)


class TrainingRunWatch(BaseModel):
    items: list[TrainingRunWatchItem]
    window_minutes: int


class ModelVersionCreateRequest(BaseModel):
    training_run_id: str
    name: str = Field(min_length=1, max_length=200)
    version: str = Field(min_length=1, max_length=64)


class ModelVersionResponse(BaseModel):
    id: str
    name: str
    version: str
    task_type: str
    training_run_id: str
    dataset_release_id: str
    selected_classes: list[str]
    class_aliases: dict[str, str]
    metrics: dict[str, float | None]
    status: str
    gates: dict[str, bool]
    artifacts: dict[str, dict]
    environment: dict[str, str]
    gate_report_path: str | None
    quality_report: dict | None = None
    created_at: datetime
    updated_at: datetime
    published_at: datetime | None
    archived_at: datetime | None


class ModelGateReportResponse(BaseModel):
    available: bool
    report: dict | None = None
    reason: str | None = None


class ModelGateRunResponse(BaseModel):
    id: str
    created_at: datetime
    status: str
    active: bool
    gates: dict[str, bool]
    onnx: dict[str, Any] | None = None
    report_path: str | None = None
    total_size_bytes: int
    diagnostics_available: bool


class ModelGateRunDeleteResponse(BaseModel):
    deleted_run_id: str
    deleted_size_bytes: int
    fallback_run_id: str | None = None
    model: ModelVersionResponse


class ImportedModelResponse(BaseModel):
    id: str
    name: str
    task_type: str
    artifact_format: str
    original_name: str
    artifact: dict[str, Any]
    status: str
    class_names: list[str]
    created_at: datetime
    updated_at: datetime


class InferenceRunCreateRequest(BaseModel):
    model_version_id: str | None = Field(default=None, min_length=1, max_length=160)
    imported_model_id: str | None = Field(default=None, min_length=1, max_length=160)
    mode: str
    runtime: str
    sources: list[str] = Field(min_length=1)
    # ``null`` means "use the latest completed threshold recommendation for
    # this model".  The API resolves and records the concrete number so the run
    # remains reproducible after a newer recommendation appears.
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_model_source(self) -> "InferenceRunCreateRequest":
        if (self.model_version_id is None) == (self.imported_model_id is None):
            raise ValueError("exactly one inference model source is required")
        return self


class InferenceBatchActionRequest(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=200)
    action: Literal["archive", "unarchive", "delete"]


class InferenceRunResponse(BaseModel):
    id: str
    model_version_id: str | None
    imported_model_id: str | None
    mode: str
    runtime: str
    sources: list[str]
    confidence: float
    status: str
    progress: float
    message: str
    output_directory: str | None
    result_path: str | None
    result: dict[str, Any] | None
    created_at: datetime
    updated_at: datetime
    finished_at: datetime | None
    archived_at: datetime | None = None


class EvaluationRunCreateRequest(BaseModel):
    kind: Literal["threshold", "false_alarm"]
    model_version_id: str | None = Field(default=None, min_length=1, max_length=160)
    inference_run_id: str | None = Field(default=None, min_length=1, max_length=160)
    split: Literal["val", "test"] = "val"
    max_images: int | None = Field(default=None, ge=1, le=5000)
    confidence: float = Field(default=DEFAULT_INFERENCE_CONFIDENCE, ge=0.0, le=1.0)
    consecutive: int = Field(default=3, ge=1, le=100)
    cooldown_seconds: float = Field(default=30.0, ge=0.0, le=3600.0)
    alarm_frame_limit: int = Field(default=200, ge=1, le=1000)
    save_frame_limit: int = Field(default=60, ge=0, le=200)

    @model_validator(mode="after")
    def validate_source(self) -> "EvaluationRunCreateRequest":
        if self.kind == "threshold":
            if not self.model_version_id:
                raise ValueError("threshold evaluation requires model_version_id")
            if self.inference_run_id:
                raise ValueError("threshold evaluation does not take an inference_run_id")
        else:
            if not self.inference_run_id:
                raise ValueError("false_alarm evaluation requires inference_run_id")
            if self.model_version_id:
                raise ValueError("false_alarm evaluation does not take a model_version_id")
        return self


class EvaluationRunResponse(BaseModel):
    id: str
    kind: str
    model_version_id: str | None
    inference_run_id: str | None
    dataset_release_id: str | None
    config: dict[str, Any]
    status: str
    progress: float
    message: str
    run_directory: str | None
    output_directory: str | None
    result_path: str | None
    result: dict[str, Any] | None = None
    created_at: datetime
    updated_at: datetime
    finished_at: datetime | None


class NegativeSampleRequest(BaseModel):
    task_id: str = Field(min_length=1, max_length=160)
    frame_indices: list[int] | None = Field(default=None, max_length=200)


class NegativeSampleResponse(BaseModel):
    evaluation_id: str
    batch_id: str
    collection_id: str
    imported_count: int
    frame_ids: list[str]
    annotation_synced: bool
    failures: list[dict[str, str]] = Field(default_factory=list)


class ThresholdRecommendationResponse(BaseModel):
    available: bool
    evaluation_id: str | None = None
    split: str | None = None
    best: dict[str, Any] | None = None
    per_class: list[dict[str, Any]] = []
    # Same-condition baseline (same split, same IoU, same ONNX graph) at the
    # confidence the product uses when no recommendation exists.  The model
    # card shows best vs baseline so "recommended" is a comparison, not a number.
    baseline: dict[str, Any] | None = None
    default_confidence: float = DEFAULT_INFERENCE_CONFIDENCE
    generated_at: datetime | None = None
    reason: str | None = None


class AnnotationSyncRequest(BaseModel):
    task_id: str


class AnnotationShapeMutationRequest(BaseModel):
    revision: int = Field(ge=0)
    class_id: int = Field(ge=0)
    class_name: str
    shape_type: str
    coordinates: list[float]
    source: str = "manual"


class AnnotationStatusRequest(BaseModel):
    revision: int = Field(ge=0)
    status: str


class AnnotationShapeResponse(BaseModel):
    id: str
    class_id: int
    class_name: str
    shape_type: str
    coordinates: list[float]
    source: str
    status: str = "confirmed"
    confidence: float | None = None
    model_source: str | None = None
    created_at: datetime
    updated_at: datetime


class AnnotationImageResponse(BaseModel):
    frame_id: str
    task_id: str
    task_type: str
    image_path: str
    width: int
    height: int
    status: str
    revision: int
    classes: list[str]
    shapes: list[AnnotationShapeResponse]
    created_at: datetime
    updated_at: datetime
    source_name: str | None = None
    frame_index: int | None = None
    timestamp_ms: int | None = None


class AnnotationImageSummaryResponse(BaseModel):
    frame_id: str
    task_id: str
    task_type: str
    status: str
    revision: int
    shape_count: int
    created_at: datetime
    updated_at: datetime
    source_name: str | None = None
    frame_index: int | None = None
    timestamp_ms: int | None = None


class AnnotationImagePageResponse(BaseModel):
    items: list[AnnotationImageSummaryResponse]
    page: int
    page_size: int
    total: int
    status_counts: dict[str, int]


class AnnotationSyncResponse(BaseModel):
    synced_count: int
    total_count: int


class AnnotationQualityIssueResponse(BaseModel):
    code: str
    severity: str
    frame_id: str
    message: str
    shape_id: str | None = None
    related_shape_id: str | None = None
    class_name: str | None = None
    object_number: int | None = None
    related_object_number: int | None = None
    source_name: str | None = None
    frame_index: int | None = None


class AnnotationQualityReportResponse(BaseModel):
    task_id: str
    scanned_images: int
    scanned_shapes: int
    images_with_issues: int
    error_count: int
    warning_count: int
    code_counts: dict[str, int] = Field(default_factory=dict)
    issues: list[AnnotationQualityIssueResponse] = Field(default_factory=list)
    truncated: bool = False


class NativeAnnotationExportRequest(BaseModel):
    task_id: str
    export_name: str = Field(min_length=1, max_length=64, pattern=SAFE_COMPONENT_RULE)


class AnnotationDetectRequest(BaseModel):
    revision: int = Field(ge=0)
    model_source: str
    confidence: float = Field(DEFAULT_INFERENCE_CONFIDENCE, ge=0.01, le=1)
    iou: float = Field(0.7, ge=0.05, le=1)


class AnnotationDetectResponse(BaseModel):
    image: "AnnotationImageResponse"
    created: int
    unmapped_classes: list[str] = Field(default_factory=list)
    model_was_loaded: bool = False


class AnnotationShapeStatusRequest(BaseModel):
    revision: int = Field(ge=0)
    status: str


class AnnotationConfirmAllRequest(BaseModel):
    revision: int = Field(ge=0)


class PrelabelStartRequest(BaseModel):
    model_source: str
    confidence: float = Field(DEFAULT_INFERENCE_CONFIDENCE, ge=0.01, le=1)
    iou: float = Field(0.7, ge=0.05, le=1)
    overwrite: bool = False


class PrelabelRunResponse(BaseModel):
    id: str
    job_id: str | None = None
    batch_id: str | None = None
    task_id: str
    model_source: str
    model_name: str
    confidence: float
    iou: float
    status: str
    frames_total: int
    frames_processed: int
    frames_skipped: int
    shapes_created: int
    unmapped_classes: list[str] = Field(default_factory=list)
    error: str | None = None
    started_at: datetime
    finished_at: datetime | None = None


class LabelModelResponse(BaseModel):
    model_source: str
    name: str
    task_type: str
    published_at: str | None = None
    mapped_classes: int
    unmapped_classes: list[str] = Field(default_factory=list)
    classes: list[str] = Field(default_factory=list)


class SamSuggestionRequest(BaseModel):
    revision: int = Field(ge=0)
    class_id: int = Field(ge=0)
    class_name: str
    model: str
    point: list[float] = Field(min_length=2, max_length=2)


class SamPreviewRequest(BaseModel):
    model: str
    positive_points: list[list[float]] = Field(min_length=1)
    negative_points: list[list[float]] = Field(default_factory=list)
    simplify: float = Field(0.2, ge=0, le=1)

    @model_validator(mode="after")
    def validate_points(self) -> "SamPreviewRequest":
        points = self.positive_points + self.negative_points
        if any(len(point) != 2 or any(value < 0 or value > 1 for value in point) for point in points):
            raise ValueError("SAM points must be normalized to [0, 1]")
        return self


class DatabaseBackupResponse(BaseModel):
    id: str
    relative_path: str
    size_bytes: int
    sha256: str
    integrity_check: str
    created_at: datetime
