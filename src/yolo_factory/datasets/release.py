import re
import shutil
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import yaml

from yolo_factory.common.hashing import sha256_file
from yolo_factory.config.models import TaskConfig
from yolo_factory.datasets.validation import validate_dataset
from yolo_factory.datasets.split_planner import (
    InsufficientPositiveGroups,
    InsufficientSplitGroups,
    SampleRef,
    SplitRatios,
    plan_grouped_split,
)
from yolo_factory.datasets.incremental_release import build_incremental_release
from yolo_factory.datasets.perceptual_groups import merge_perceptual_duplicates
from yolo_factory.datasets.split_index import write_split_index
from yolo_factory.manifests.writer import write_manifest
from yolo_factory.registry.database import Registry, session_scope
from yolo_factory.registry.models import AnnotationExport, DatasetRelease

SEMANTIC_VERSION = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


class DvcClient(Protocol):
    def add(self, path: Path) -> None: ...


@dataclass(frozen=True)
class DatasetReleaseResult:
    release_id: str
    release_path: Path
    version: str
    status: str


def _write_data_yaml(path: Path, task: TaskConfig) -> None:
    dataset_root = path.parent
    train_path = "train/images"
    val_path = "val/images" if (dataset_root / "val" / "images").is_dir() else train_path
    test_path = "test/images" if (dataset_root / "test" / "images").is_dir() else val_path
    path.write_text(
        yaml.safe_dump(
            {
                "names": task.classes,
                "nc": len(task.classes),
                "path": ".",
                "test": test_path,
                "train": train_path,
                "val": val_path,
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def _write_checksums(root: Path) -> Path:
    checksum_path = root / "checksums.sha256"
    lines = [
        f"{sha256_file(path)}  {path.relative_to(root).as_posix()}"
        for path in sorted(root.rglob("*"))
        if path.is_file() and path != checksum_path
    ]
    checksum_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return checksum_path


def _set_status(
    registry: Registry,
    release_id: str,
    status: str,
    *, actor_id: str | None = None,
) -> None:
    with session_scope(registry) as session:
        release = session.get(DatasetRelease, release_id)
        if release is None:
            raise ValueError(f"unknown dataset release: {release_id}")
        release.status = status
        if actor_id is not None:
            release.updated_by = actor_id
            if status == 'published':
                release.published_by = actor_id


def release_dataset(
    task: TaskConfig,
    annotation_import_id: str,
    version: str,
    storage_root: Path,
    registry: Registry,
    dvc: DvcClient,
    *,
    display_name: str,
    split_ratios: dict[str, int] | None = None,
    split_seed: int = 42,
    split_mode: str = "baseline",
    base_release_id: str | None = None,
    actor_id: str | None = None,
) -> DatasetReleaseResult:
    if SEMANTIC_VERSION.fullmatch(version) is None:
        raise ValueError(f"invalid semantic version: {version}")
    release_id = f"dataset-{task.task_id}-{version}"
    release_root = storage_root / "dataset-releases" / task.task_id
    release_path = release_root / f"dataset-v{version}"
    staging_path = release_root / f"dataset-v{version}.staging"

    base_release_path: Path | None = None
    with session_scope(registry) as session:
        annotation_export = session.get(AnnotationExport, annotation_import_id)
        if annotation_export is None or annotation_export.task_id != task.task_id:
            raise ValueError(f"unknown annotation import for task: {annotation_import_id}")
        existing = session.get(DatasetRelease, release_id)
        if existing is not None:
            if existing.status != "dvc_failed":
                raise ValueError(f"dataset release already exists: {release_id}")
            if not release_path.is_dir():
                raise ValueError("failed DVC release data is missing")
            try:
                dvc.add(release_path)
            except Exception:
                raise
            _set_status(registry, release_id, "published", actor_id=actor_id)
            return DatasetReleaseResult(release_id, release_path, version, "published")
        source_zip = storage_root / annotation_export.zip_path
        source_root = source_zip.parent / "extracted"
        if split_mode == "incremental_train_only":
            if not base_release_id:
                raise ValueError("base_release_id is required for incremental_train_only")
            base_release = session.get(DatasetRelease, base_release_id)
            if (
                base_release is None
                or base_release.task_id != task.task_id
                or base_release.status != "published"
            ):
                raise ValueError(f"unknown published base dataset release: {base_release_id}")
            base_release_path = storage_root / base_release.release_path
            if not base_release_path.is_dir():
                raise ValueError(f"base dataset release data is missing: {base_release_id}")
        elif split_mode != "baseline":
            raise ValueError(f"unknown split mode: {split_mode}")

    if release_path.exists():
        raise ValueError(f"dataset release path already exists: {release_path}")
    if not source_root.is_dir():
        raise ValueError(f"annotation extraction is missing: {source_root}")
    shutil.rmtree(staging_path, ignore_errors=True)
    staging_path.mkdir(parents=True)
    try:
        source_index_path = source_root / "source-index.json"
        split_metadata: dict = {}
        if split_mode == "incremental_train_only":
            assert base_release_path is not None
            split_metadata = build_incremental_release(
                source_root=source_root,
                base_release_root=base_release_path,
                destination=staging_path,
                base_release_id=base_release_id or "",
                version=version,
            )
        elif source_index_path.is_file():
            entries = json.loads(source_index_path.read_text(encoding="utf-8"))
            requested = split_ratios or {"train": 70, "val": 20, "test": 10}
            # Static image imports give every upload its own source group, so
            # near-duplicate shots of one scene would otherwise be free to
            # land on opposite sides of the train/val boundary.  Merge them
            # into one group before planning the split.
            grouping = merge_perceptual_duplicates(entries, source_root)
            source_groups = grouping.groups

            def _has_annotation(entry: dict) -> bool:
                label = source_root / "train" / "labels" / f"{Path(entry['image_name']).stem}.txt"
                try:
                    return bool(label.read_text(encoding="utf-8").strip())
                except OSError:
                    return False

            try:
                plan = plan_grouped_split(
                    [
                        SampleRef(entry["frame_id"], source_groups[entry["frame_id"]], _has_annotation(entry))
                        for entry in entries
                    ],
                    SplitRatios(requested["train"], requested["val"], requested["test"]),
                    seed=split_seed,
                )
            except (InsufficientSplitGroups, InsufficientPositiveGroups) as exc:
                raise ValueError(
                    f"{exc}; perceptual grouping merged {grouping.source_groups} source groups "
                    f"into {grouping.effective_groups} at Hamming distance "
                    f"{grouping.max_hamming_distance}"
                ) from exc
            for entry in entries:
                split = plan.split_for(entry["frame_id"])
                source_image = source_root / "train" / "images" / entry["image_name"]
                source_label = source_root / "train" / "labels" / f"{Path(entry['image_name']).stem}.txt"
                target_image = staging_path / split / "images" / source_image.name
                target_label = staging_path / split / "labels" / source_label.name
                target_image.parent.mkdir(parents=True, exist_ok=True)
                target_label.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_image, target_image)
                shutil.copy2(source_label, target_label)
            write_split_index(
                staging_path / "split-index.json",
                strategy="grouped-stratified",
                samples=[
                    {
                        "frame_id": entry["frame_id"],
                        "image_name": entry["image_name"],
                        "source_group": source_groups[entry["frame_id"]],
                        "image_sha256": entry.get("image_sha256")
                        or sha256_file(source_root / "train" / "images" / entry["image_name"]),
                        "label_sha256": entry.get("label_sha256")
                        or sha256_file(
                            source_root / "train" / "labels" / f"{Path(entry['image_name']).stem}.txt"
                        ),
                        "split": plan.split_for(entry["frame_id"]),
                        "assignment_reason": "grouped-stratified",
                        "first_assigned_release": version,
                    }
                    for entry in entries
                ],
            )
            split_metadata = {
                "split_strategy": "grouped-stratified",
                "requested_ratios": plan.requested_ratios,
                "actual_ratios": plan.actual_ratios,
                "split_counts": plan.counts,
                "split_positive_counts": plan.positive_counts,
                "split_seed": split_seed,
                "grouping_strategy": "source-group+perceptual-hash",
                "perceptual_grouping": grouping.summary(),
                "split_index": "split-index.json",
            }
        else:
            for split in ("train", "val", "test"):
                source_split = source_root / split
                if source_split.exists():
                    shutil.copytree(source_split, staging_path / split)
        _write_data_yaml(staging_path / "data.yaml", task)
        report = validate_dataset(staging_path, task)
        if report.has_errors:
            codes = sorted({issue.code for issue in report.issues})
            raise ValueError(f"dataset validation failed: {', '.join(codes)}")
        write_manifest(
            staging_path / "manifest.yaml",
            {
                "annotation_import_id": annotation_import_id,
                "display_name": display_name,
                "sample_count": report.sample_count,
                "task_id": task.task_id,
                "task_type": task.task_type,
                "version": version,
                **split_metadata,
            },
        )
        _write_checksums(staging_path)
        release_root.mkdir(parents=True, exist_ok=True)
        staging_path.replace(release_path)
    except Exception:
        shutil.rmtree(staging_path, ignore_errors=True)
        raise

    with session_scope(registry) as session:
        session.add(
            DatasetRelease(
                id=release_id,
                task_id=task.task_id,
                annotation_export_id=annotation_import_id,
                display_name=display_name,
                version=version,
                release_path=release_path.relative_to(storage_root).as_posix(),
                status="dvc_failed",
                created_by=actor_id,
                updated_by=actor_id,
            )
        )
    try:
        dvc.add(release_path)
    except Exception:
        raise
    _set_status(registry, release_id, "published", actor_id=actor_id)
    return DatasetReleaseResult(release_id, release_path, version, "published")
