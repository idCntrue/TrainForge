"""Compare two immutable dataset releases of the same task.

The question this answers is the one behind every "the new model is better"
claim: *what changed in the data?*  Releases are immutable and carry a
``split-index.json`` with per-image and per-label hashes, so a diff needs no
re-export — only the two release directories.

Labels are ordinary YOLO text files (detection boxes or segmentation polygons);
the first token is the class id.  Class counts and their deltas are reported
per class id so a renamed class stays comparable.

Wulabel stores versions as local snapshots in ``versions.rs``; this module is an
independent implementation against our released dataset layout.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from yolo_factory.datasets.split_index import read_split_index
from yolo_factory.registry.database import Registry, session_scope
from yolo_factory.registry.models import DatasetRelease, Task

SPLITS = ("train", "val", "test")
CHANGED_SAMPLE_LIMIT = 200


class DatasetReleaseComparisonError(ValueError):
    """The two releases cannot be compared; the message is user-facing."""

    def __init__(self, message: str, *, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


def _class_names(release_root: Path) -> list[str]:
    data = yaml.safe_load((release_root / "data.yaml").read_text(encoding="utf-8")) or {}
    names = data.get("names") or []
    if isinstance(names, dict):  # ultralytics accepts {0: 'a', 1: 'b'}
        names = [names[key] for key in sorted(names)]
    return [str(name) for name in names]


def _count_labels(label_path: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    try:
        text = label_path.read_text(encoding="utf-8")
    except OSError:
        return counts
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            class_id = int(float(parts[0]))
        except ValueError:
            continue
        key = str(class_id)
        counts[key] = counts.get(key, 0) + 1
    return counts


def _load_snapshot(registry: Registry, storage_root: Path, release_id: str, label: str) -> dict[str, Any]:
    with session_scope(registry) as session:
        release = session.get(DatasetRelease, release_id)
        if release is None:
            raise DatasetReleaseComparisonError(f"{label}数据集版本不存在：{release_id}", status_code=404)
        record = {
            "id": release.id,
            "version": release.version,
            "display_name": release.display_name or release.task_id,
            "task_id": release.task_id,
            "status": release.status,
            "release_path": release.release_path,
            "created_at": release.created_at,
        }
        task = session.get(Task, release.task_id)
        task_type = task.task_type if task is not None else "detect"

    release_root = (storage_root / record["release_path"]).resolve()
    if not release_root.is_dir():
        raise DatasetReleaseComparisonError(
            f"{label}数据集版本目录不存在：{record['release_path']}", status_code=409
        )
    try:
        release_root.relative_to(storage_root.resolve())
    except ValueError as exc:
        raise DatasetReleaseComparisonError(f"{label}数据集版本目录不在存储根目录内", status_code=409) from exc

    index = read_split_index(release_root)
    samples: dict[str, dict[str, Any]] = {}
    missing_labels = 0
    for sample in index["samples"]:
        name = sample.get("image_name")
        if not name:
            continue
        split = str(sample.get("split") or "")
        label_path = release_root / split / "labels" / f"{Path(name).stem}.txt"
        if label_path.is_file():
            class_counts = _count_labels(label_path)
        else:
            missing_labels += 1
            class_counts = {}
        samples[name] = {
            "image_name": name,
            "frame_id": sample.get("frame_id"),
            "split": split,
            "image_sha256": sample.get("image_sha256"),
            "label_sha256": sample.get("label_sha256"),
            "class_counts": class_counts,
            "box_count": sum(class_counts.values()),
        }

    return {
        **record,
        "task_type": task_type,
        "root": release_root,
        "class_names": _class_names(release_root),
        "samples": samples,
        "missing_labels": missing_labels,
        "split_counts": {
            split: sum(1 for sample in samples.values() if sample["split"] == split)
            for split in SPLITS
        },
    }


def _sample_view(sample: dict[str, Any], class_names: list[str]) -> dict[str, Any]:
    counts = sample["class_counts"]
    return {
        "image_name": sample["image_name"],
        "frame_id": sample.get("frame_id"),
        "split": sample["split"],
        "box_count": sample["box_count"],
        "class_counts": [
            {
                "class_id": int(key),
                "class_name": class_names[int(key)] if int(key) < len(class_names) else key,
                "boxes": value,
            }
            for key, value in sorted(counts.items(), key=lambda item: int(item[0]))
        ],
    }


def compare_dataset_releases(
    registry: Registry,
    storage_root: Path,
    *,
    base_id: str,
    target_id: str,
) -> dict[str, Any]:
    if base_id == target_id:
        raise DatasetReleaseComparisonError("基线版本和目标版本相同", status_code=422)
    base = _load_snapshot(registry, storage_root, base_id, "基线")
    target = _load_snapshot(registry, storage_root, target_id, "目标")
    if base["task_id"] != target["task_id"]:
        raise DatasetReleaseComparisonError("两个版本属于不同任务，不能对比", status_code=422)

    base_samples = base["samples"]
    target_samples = target["samples"]
    base_names = set(base_samples)
    target_names = set(target_samples)

    added = [_sample_view(target_samples[name], target["class_names"]) for name in sorted(target_names - base_names)]
    removed = [_sample_view(base_samples[name], base["class_names"]) for name in sorted(base_names - target_names)]
    image_changed: list[dict[str, Any]] = []
    label_changed: list[dict[str, Any]] = []
    split_changed: list[dict[str, Any]] = []
    unchanged = 0
    for name in sorted(base_names & target_names):
        before = base_samples[name]
        after = target_samples[name]
        image_differs = bool(before.get("image_sha256") and after.get("image_sha256")
                             and before["image_sha256"] != after["image_sha256"])
        label_differs = bool(before.get("label_sha256") and after.get("label_sha256")
                             and before["label_sha256"] != after["label_sha256"])
        split_differs = before["split"] != after["split"]
        if image_differs:
            image_changed.append(_sample_view(after, target["class_names"]))
        if label_differs:
            label_changed.append({
                **_sample_view(after, target["class_names"]),
                "base_box_count": before["box_count"],
                "target_box_count": after["box_count"],
            })
        if split_differs:
            split_changed.append({
                **_sample_view(after, target["class_names"]),
                "base_split": before["split"],
                "target_split": after["split"],
            })
        if not (image_differs or label_differs or split_differs):
            unchanged += 1

    class_count = max(len(base["class_names"]), len(target["class_names"]))
    classes: list[dict[str, Any]] = []
    for class_id in range(class_count):
        base_boxes = sum(
            int(sample["class_counts"].get(str(class_id), 0)) for sample in base_samples.values()
        )
        target_boxes = sum(
            int(sample["class_counts"].get(str(class_id), 0)) for sample in target_samples.values()
        )
        name = (
            target["class_names"][class_id]
            if class_id < len(target["class_names"])
            else base["class_names"][class_id]
        )
        classes.append({
            "class_id": class_id,
            "class_name": name,
            "base_boxes": base_boxes,
            "target_boxes": target_boxes,
            "delta": target_boxes - base_boxes,
        })

    split_summary = []
    for split in SPLITS:
        split_summary.append({
            "split": split,
            "base_images": base["split_counts"].get(split, 0),
            "target_images": target["split_counts"].get(split, 0),
            "added": sum(1 for item in added if item["split"] == split),
            "removed": sum(1 for item in removed if item["split"] == split),
        })

    def capped(items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
        return items[:CHANGED_SAMPLE_LIMIT], len(items) > CHANGED_SAMPLE_LIMIT

    added_page, added_truncated = capped(added)
    removed_page, removed_truncated = capped(removed)
    image_page, image_truncated = capped(image_changed)
    label_page, label_truncated = capped(label_changed)
    # A single re-split moves hundreds of images; the split table already
    # carries the totals, so the list is capped like the other change lists.
    split_page, split_truncated = capped(split_changed)

    return {
        "schema_version": 1,
        "base": {
            "id": base["id"],
            "version": base["version"],
            "display_name": base["display_name"],
            "task_id": base["task_id"],
            "created_at": base["created_at"].isoformat() if base["created_at"] else None,
            "sample_count": len(base_samples),
            "split_counts": base["split_counts"],
            "missing_labels": base["missing_labels"],
        },
        "target": {
            "id": target["id"],
            "version": target["version"],
            "display_name": target["display_name"],
            "task_id": target["task_id"],
            "created_at": target["created_at"].isoformat() if target["created_at"] else None,
            "sample_count": len(target_samples),
            "split_counts": target["split_counts"],
            "missing_labels": target["missing_labels"],
        },
        "summary": {
            "added": len(added),
            "removed": len(removed),
            "image_changed": len(image_changed),
            "label_changed": len(label_changed),
            "split_changed": len(split_changed),
            "unchanged": unchanged,
        },
        "split_summary": split_summary,
        "classes": classes,
        "class_names_changed": base["class_names"] != target["class_names"],
        "added": added_page,
        "removed": removed_page,
        "image_changed": image_page,
        "label_changed": label_page,
        "split_changed": split_page,
        "truncated": {
            "added": added_truncated,
            "removed": removed_truncated,
            "image_changed": image_truncated,
            "label_changed": label_truncated,
            "split_changed": split_truncated,
        },
    }
