"""Run a matched copy_paste ablation through the normal training pipeline.

Two runs share every setting except ``copy_paste``: a control arm at 0.0 and a
treatment arm at the value given by ``--copy-paste``. The control can also reuse
an existing run when its spec matches, which saves one full training pass.

The comparison reads each run's own ``test-metrics.json`` and reports per-class
mAP so a gain in a long-tail class is visible instead of being averaged away.

Examples:
    python scripts/ablation_copy_paste.py --epochs 60 --copy-paste 0.3
    python scripts/ablation_copy_paste.py --only control --epochs 60
    python scripts/ablation_copy_paste.py --compare training-aaa training-bbb
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from yolo_factory.api.task_metadata import decode_task_classes  # noqa: E402
from yolo_factory.config.loader import load_system_config  # noqa: E402
from yolo_factory.datasets.quality import analyze_dataset_quality  # noqa: E402
from yolo_factory.registry.database import create_registry, session_scope  # noqa: E402
from yolo_factory.registry.models import DatasetRelease, Task  # noqa: E402
from yolo_factory.training.executor import LocalTrainingExecutor  # noqa: E402
from yolo_factory.training.models import TrainingRunSpec  # noqa: E402
from yolo_factory.training.repository import TrainingRunRepository  # noqa: E402
from yolo_factory.training.resource_policy import TrainingResourcePolicy  # noqa: E402

# Same augmentation as training-d1559 / training-4884e3, so the only variable
# is copy_paste.
BASE_AUGMENTATION = {
    "copy_paste": 0.0,
    "degrees": 5.0,
    "fliplr": 0.0,
    "hsv_h": 0.015,
    "hsv_s": 0.55,
    "hsv_v": 0.35,
    "mixup": 0.0,
    "mosaic": 0.8,
    "scale": 0.5,
    "translate": 0.1,
}

TERMINAL = {"completed", "failed", "cancelled", "interrupted"}


def storage_root() -> Path:
    config_path = Path(os.environ.get("YOLO_FACTORY_SYSTEM_CONFIG", "configs/system.yaml"))
    return load_system_config(config_path).storage_root


def resolve_release(registry, release_id: str | None):
    with session_scope(registry) as session:
        if release_id:
            release = session.get(DatasetRelease, release_id)
        else:
            release = (
                session.query(DatasetRelease)
                .filter(DatasetRelease.status == "published")
                .order_by(DatasetRelease.created_at.desc())
                .first()
            )
        if release is None or release.status != "published":
            raise SystemExit(f"published dataset release not found: {release_id or '(latest)'}")
        task = session.get(Task, release.task_id)
        if task is None:
            raise SystemExit(f"dataset task is missing for release {release.id}")
        classes, _ = decode_task_classes(task.classes_json)
        return release.id, release.release_path, task.task_type, classes


def build_spec(args, release_id: str, task_type: str, classes: list[str], copy_paste: float, label: str) -> TrainingRunSpec:
    augmentation = dict(BASE_AUGMENTATION)
    augmentation["copy_paste"] = copy_paste
    return TrainingRunSpec(
        name=f"ablation-cp{int(copy_paste * 100):02d}-{label}",
        task_type=task_type,
        dataset_release_id=release_id,
        base_model=args.base_model,
        epochs=args.epochs,
        batch=args.batch,
        image_size=args.image_size,
        device=args.device,
        selected_classes=tuple(classes),
        preset_id="custom",
        patience=args.patience,
        optimizer=args.optimizer,
        close_mosaic=args.close_mosaic,
        augment_profile="conservative",
        augmentation=augmentation,
    )


def release_paths(root: Path, stored: str) -> tuple[Path, Path]:
    base = Path(stored)
    base = (base if base.is_absolute() else root / base).resolve()
    return base, base / "data.yaml"


def create_and_start(repository, executor, spec: TrainingRunSpec, release_path: Path) -> str:
    run_id = f"training-{uuid.uuid4().hex}"
    repository.create(spec, run_id=run_id)
    executor.start(
        run_id,
        dataset_release_path=release_path,
        data_yaml_path=release_path / "data.yaml",
    )
    return run_id


def wait_for(repository, run_id: str, poll_seconds: int, executor=None) -> str:
    last_epoch = None
    started = time.monotonic()
    while True:
        # The runner writes progress.jsonl; the database row only advances when a
        # refresh ingests those events. Without this the loop waits forever on a
        # run that already finished.
        run = executor.refresh(run_id) if executor is not None else repository.get_required(run_id)
        if run.status in TERMINAL:
            elapsed = time.monotonic() - started
            print(f"  {run_id} -> {run.status} in {elapsed / 60:.1f} min: {run.message}")
            return run.status
        if run.epoch != last_epoch:
            last_epoch = run.epoch
            progress = f"{run.progress:.0f}%"
            eta = ""
            print(f"  [{run.status}] {progress} {run.phase} epoch={run.epoch}/{run.total_epochs} {run.message}", flush=True)
        time.sleep(poll_seconds)


def load_metrics(run_directory: Path) -> dict:
    path = run_directory / "test-metrics.json"
    if not path.is_file():
        raise SystemExit(f"missing test metrics: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def test_instance_counts(run_directory: Path) -> dict[str, int]:
    path = run_directory / "dataset-quality.json"
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {name: int(splits.get("test", 0)) for name, splits in payload.get("class_instances", {}).items()}


def compare(repository, control_id: str, treatment_id: str) -> str:
    control = repository.get_required(control_id)
    treatment = repository.get_required(treatment_id)
    control_spec, treatment_spec = control.spec, treatment.spec
    for field in ("epochs", "batch", "image_size", "base_model", "dataset_release_id", "augment_profile"):
        if getattr(control_spec, field) != getattr(treatment_spec, field):
            raise SystemExit(f"runs are not comparable: {field} differs ({getattr(control_spec, field)} vs {getattr(treatment_spec, field)})")
    base_aug = dict(control_spec.augmentation)
    treat_aug = dict(treatment_spec.augmentation)
    differing = {key for key in set(base_aug) | set(treat_aug) if base_aug.get(key) != treat_aug.get(key)}
    if differing != {"copy_paste"}:
        raise SystemExit(f"runs are not comparable: augmentation differs in {sorted(differing)}")

    control_metrics = load_metrics(Path(control.run_directory))
    treatment_metrics = load_metrics(Path(treatment.run_directory))
    instances = test_instance_counts(Path(control.run_directory))
    key = "map50_95_mask" if control_spec.task_type == "segment" else "map50_95_box"

    lines = [
        f"# copy_paste ablation: {control_id} vs {treatment_id}",
        "",
        f"- copy_paste: {base_aug.get('copy_paste')} -> {treat_aug.get('copy_paste')}",
        f"- epochs: {control_spec.epochs}, batch: {control_spec.batch}, imgsz: {control_spec.image_size}",
        f"- dataset: {control_spec.dataset_release_id}, base: {control_spec.base_model}",
        "",
        "| class | test instances | control mAP50-95 | treatment mAP50-95 | delta |",
        "|---|---|---|---|---|",
    ]
    control_rows = {row["class_id"]: row for row in control_metrics.get("per_class", [])}
    treatment_rows = {row["class_id"]: row for row in treatment_metrics.get("per_class", [])}
    for class_id in sorted(control_rows):
        control_row = control_rows[class_id]
        treatment_row = treatment_rows.get(class_id, {})
        before, after = control_row.get("map50_95"), treatment_row.get("map50_95")
        delta = "n/a" if before is None or after is None else f"{after - before:+.4f}"
        name = control_row.get("class_name")
        count = instances.get(name, "")
        lines.append(f"| {name} | {count} | {fmt(before)} | {fmt(after)} | {delta} |")
    lines.append(f"| **overall** | | {fmt(control_metrics['overall'].get(key))} | {fmt(treatment_metrics['overall'].get(key))} | "
                 f"{delta_text(control_metrics['overall'].get(key), treatment_metrics['overall'].get(key))} |")
    report = "\n".join(lines)
    report_path = REPO_ROOT / "artifacts" / f"ablation-copy-paste-{datetime.now().strftime('%Y%m%d-%H%M')}.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report + "\n", encoding="utf-8")
    print("\n" + report)
    print(f"\nreport: {report_path}")
    return report


def fmt(value) -> str:
    return "null" if value is None else f"{float(value):.4f}"


def delta_text(before, after) -> str:
    if before is None or after is None:
        return "n/a"
    return f"{after - before:+.4f}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-release-id", default=None, help="default: latest published release")
    parser.add_argument("--base-model", default="yolo26s-seg.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--optimizer", default="auto")
    parser.add_argument("--close-mosaic", type=int, default=15)
    parser.add_argument("--copy-paste", type=float, default=0.3)
    parser.add_argument("--only", choices=["control", "treatment"], default=None)
    parser.add_argument("--control-run-id", default=None, help="reuse this run as the control arm")
    parser.add_argument("--poll-seconds", type=int, default=20)
    parser.add_argument("--compare", nargs=2, metavar=("CONTROL", "TREATMENT"), default=None)
    args = parser.parse_args()

    root = storage_root()
    registry = create_registry(root / "registry" / "factory.db")
    repository = TrainingRunRepository(registry)

    if args.compare:
        compare(repository, *args.compare)
        return 0

    release_id, release_path, task_type, classes = resolve_release(registry, args.dataset_release_id)
    resolved_release, _ = release_paths(root, release_path)
    quality = analyze_dataset_quality(resolved_release, class_names=classes)
    if quality.blockers:
        raise SystemExit("dataset quality blockers: " + ", ".join(quality.blockers))
    print(f"release={release_id} task={task_type} classes={len(classes)} epochs={args.epochs}")

    memory = TrainingResourcePolicy.from_environment(os.environ)
    memory.validate_request(task_type, args.device, batch=args.batch, image_size=args.image_size)

    executor = LocalTrainingExecutor(repository, root, engine="ultralytics")
    executor.recover_stale_runs()

    arms: list[tuple[str, float, str | None]] = []
    if args.only != "treatment":
        arms.append(("control", 0.0, args.control_run_id))
    if args.only != "control":
        arms.append(("treatment", args.copy_paste, None))

    run_ids: dict[str, str] = {}
    for label, copy_paste, existing in arms:
        if existing:
            run = repository.get_required(existing)
            expected = build_spec(args, release_id, task_type, classes, copy_paste, label)
            for field in ("epochs", "batch", "image_size", "base_model", "dataset_release_id", "task_type", "augment_profile"):
                if getattr(run.spec, field) != getattr(expected, field):
                    raise SystemExit(f"{existing} cannot be the control: {field} differs")
            if dict(run.spec.augmentation) != expected.augmentation:
                raise SystemExit(f"{existing} cannot be the control: augmentation differs")
            print(f"{label}: reusing {existing}")
            run_ids[label] = existing
            continue
        spec = build_spec(args, release_id, task_type, classes, copy_paste, label)
        run_id = create_and_start(repository, executor, spec, resolved_release)
        run_ids[label] = run_id
        print(f"{label}: started {run_id} (copy_paste={copy_paste})")
        status = wait_for(repository, run_id, args.poll_seconds, executor)
        if status != "completed":
            raise SystemExit(f"{label} arm did not complete: {status}")

    if "control" in run_ids and "treatment" in run_ids:
        compare(repository, run_ids["control"], run_ids["treatment"])
    else:
        print("single arm finished:", json.dumps(run_ids))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
