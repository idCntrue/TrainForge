import csv
from dataclasses import dataclass
from pathlib import Path


def resumable_last_weight(run) -> Path | None:
    """Find the last.pt a run can be continued from, if one survived.

    Ultralytics keeps the checkpoint inside the run's own ultralytics/
    directory, but a resumed child records the absolute path of the parent's
    checkpoint in its artifacts, so both have to be considered.
    """
    candidates: list[Path] = []
    recorded = (getattr(run, "artifacts", None) or {}).get("last_pt")
    if recorded:
        candidates.append(Path(recorded))
    run_directory = getattr(run, "run_directory", None)
    if run_directory:
        candidates.append(Path(run_directory) / "ultralytics" / "weights" / "last.pt")
    for candidate in candidates:
        try:
            if candidate.is_file() and candidate.stat().st_size > 0:
                return candidate.resolve()
        except OSError:
            continue
    return None


def checkpoint_completed_epochs(checkpoint: Path) -> int:
    """How many epochs the checkpoint's training already finished.

    Ultralytics writes one row per finished epoch into results.csv next to the
    weights/ directory.  A checkpoint whose training ran to completion is
    stripped of its optimizer state, so "last.pt exists" alone does not mean
    it can be continued.
    """
    results = checkpoint.parent.parent / "results.csv"
    try:
        with results.open(encoding="utf-8", newline="") as stream:
            epochs = [
                int(row["epoch"])
                for row in csv.DictReader(stream)
                if (row.get("epoch") or "").strip().isdigit()
            ]
    except (OSError, ValueError):
        return 0
    return max(epochs, default=0)


def resume_point(run, target_epochs: int | None = None) -> Path | None:
    """The checkpoint a run can still be continued from, or None.

    Requires both a surviving last.pt and unfinished epochs: once a checkpoint
    has run all of its epochs its optimizer state is gone, and asking
    ultralytics to resume it silently falls back to starting a new training.
    """
    checkpoint = resumable_last_weight(run)
    if checkpoint is None:
        return None
    target = target_epochs if target_epochs is not None else getattr(run.spec, "epochs", None)
    if target and checkpoint_completed_epochs(checkpoint) >= int(target):
        return None
    return checkpoint


@dataclass(frozen=True)
class SafeRetryPlan:
    allowed: bool
    batch: int
    image_size: int
    preset_id: str
    reason: str


@dataclass(frozen=True)
class EvaluationRecoveryPlan:
    allowed: bool
    best_weight_path: str | None
    reason: str


_PREREQUISITES = {
    "disk_full": "磁盘空间不足，请先清理或扩容",
    "dataset_invalid": "数据集无效，请修复并重新发布数据集",
    "base_model_unavailable": "基础模型不可用，请检查或重新上传权重",
    "device_unavailable": "训练设备不可用，请选择可用设备",
    "dependency_import": "训练依赖缺失，请重新构建训练镜像",
}
_IMAGE_STEPS = (640, 512, 416, 320)


def plan_safe_retry(
    *, task_type: str, device: str, batch: int, image_size: int, failure_code: str,
) -> SafeRetryPlan:
    del task_type
    if failure_code in _PREREQUISITES:
        return SafeRetryPlan(False, batch, image_size, "", _PREREQUISITES[failure_code])
    if failure_code not in {"resource_limit", "runner_failed"}:
        return SafeRetryPlan(False, batch, image_size, "", "该故障不支持自动安全重试")

    next_batch = max(1, batch // 2) if batch > 1 else batch
    next_image_size = image_size
    if batch <= 1:
        supported = [size for size in _IMAGE_STEPS if size < image_size]
        if not supported:
            return SafeRetryPlan(False, batch, image_size, "", "已达到最低安全参数，请先排查技术诊断")
        next_image_size = supported[0]
    preset_id = "cpu-balanced" if device.lower().startswith("cpu") else "gpu-quality"
    return SafeRetryPlan(True, next_batch, next_image_size, preset_id, "已降低单次训练资源占用")
