from dataclasses import dataclass, field
from datetime import datetime


@dataclass(frozen=True)
class TrainingRunSpec:
    name: str
    task_type: str
    dataset_release_id: str
    base_model: str
    epochs: int
    batch: int
    image_size: int
    device: str
    selected_classes: tuple[str, ...] = ()
    class_aliases: dict[str, str] = field(default_factory=dict)
    base_weight_source: str | None = None
    base_weight_ref: str | None = None
    weight_mapping: dict | None = None
    weight_mapping_confirmed: bool = False
    source_run_id: str | None = None
    execution_mode: str = "train"
    retry_strategy: str | None = None
    request_id: str | None = None
    preset_id: str = "custom"
    patience: int = 20
    optimizer: str = "auto"
    close_mosaic: int = 10
    augment_profile: str = "standard"
    augmentation: dict[str, float] = field(default_factory=dict)
    lr0: float | None = None
    # Reproducibility: ultralytics seeds every RNG from this value.  Keeping it
    # in the spec (and so in manifest.json) is what makes two runs comparable.
    # None means a pre-0.3.1 record that never stored a seed; such a run is
    # replayed without a seed instead of pretending it used 42.
    seed: int | None = 42
    # deterministic=True forces cuDNN into deterministic kernels; slower, and
    # some operators refuse it.  It is also ultralytics' own default, so keeping
    # it on preserves the behaviour of every run made before this field existed.
    deterministic: bool | None = True
    # Non-blocking dataset/weight observations recorded at creation time,
    # e.g. selected classes that have zero instances in the training split.
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class TrainingRun:
    id: str
    spec: TrainingRunSpec
    status: str
    progress: float
    phase: str
    message: str
    pid: int | None
    run_directory: str | None
    heartbeat_at: datetime | None
    created_at: datetime
    updated_at: datetime
    finished_at: datetime | None
    exit_code: int | None
    cancel_requested_at: datetime | None
    epoch: int | None = None
    total_epochs: int | None = None
    metrics: dict[str, float | None] = field(default_factory=dict)
    artifacts: dict[str, str | None] = field(default_factory=dict)
    note: str | None = None
