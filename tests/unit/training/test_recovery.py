from pathlib import Path
from types import SimpleNamespace

from yolo_factory.training.recovery import checkpoint_completed_epochs, plan_safe_retry, resume_point


def _checkpoint_directory(root: Path, epochs: int) -> Path:
    """A run directory shaped like ultralytics leaves it after `epochs` epochs."""
    save_dir = root / "ultralytics"
    weights = save_dir / "weights"
    weights.mkdir(parents=True)
    (weights / "last.pt").write_bytes(b"ckpt")
    rows = ["epoch,time,train/box_loss"] + [f"{index},{index * 2},1.0" for index in range(1, epochs + 1)]
    (save_dir / "results.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return root


def _run(run_directory: Path | None, *, epochs: int, last_pt: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        artifacts={"last_pt": last_pt} if last_pt else {},
        run_directory=str(run_directory) if run_directory else None,
        spec=SimpleNamespace(epochs=epochs),
    )


def test_checkpoint_epoch_count_comes_from_results_csv(tmp_path: Path) -> None:
    root = _checkpoint_directory(tmp_path / "run", epochs=3)

    assert checkpoint_completed_epochs(root / "ultralytics" / "weights" / "last.pt") == 3


def test_resume_point_requires_epochs_left(tmp_path: Path) -> None:
    interrupted = _checkpoint_directory(tmp_path / "interrupted", epochs=3)
    finished = _checkpoint_directory(tmp_path / "finished", epochs=8)

    assert resume_point(_run(interrupted, epochs=8)) is not None
    assert resume_point(_run(finished, epochs=8)) is None


def test_resume_point_follows_a_resumed_childs_recorded_checkpoint(tmp_path: Path) -> None:
    parent = _checkpoint_directory(tmp_path / "parent", epochs=8)
    child = tmp_path / "child"
    child.mkdir()

    # The child never wrote its own weights; its artifacts point into the parent,
    # whose results.csv now proves the checkpoint has nothing left to run.
    assert resume_point(_run(child, epochs=8, last_pt=str(parent / "ultralytics" / "weights" / "last.pt"))) is None


def test_resume_point_is_none_without_a_checkpoint(tmp_path: Path) -> None:
    assert resume_point(_run(tmp_path / "empty", epochs=8)) is None


def test_resource_failure_reduces_batch_before_image_size() -> None:
    plan = plan_safe_retry(
        task_type="segment", device="cpu", batch=2, image_size=640,
        failure_code="resource_limit",
    )

    assert plan.allowed is True
    assert plan.batch == 1
    assert plan.image_size == 640
    assert plan.preset_id == "cpu-balanced"


def test_resource_failure_reduces_image_after_batch_reaches_one() -> None:
    plan = plan_safe_retry(
        task_type="segment", device="cpu", batch=1, image_size=640,
        failure_code="resource_limit",
    )

    assert plan.allowed is True
    assert plan.batch == 1
    assert plan.image_size == 512


def test_non_retryable_failure_requires_user_action() -> None:
    plan = plan_safe_retry(
        task_type="segment", device="cpu", batch=1, image_size=640,
        failure_code="disk_full",
    )

    assert plan.allowed is False
    assert "磁盘" in plan.reason
