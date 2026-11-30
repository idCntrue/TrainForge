import json
from pathlib import Path

import pytest
import yaml

from yolo_factory.datasets.release_diff import (
    DatasetReleaseComparisonError,
    compare_dataset_releases,
)
from yolo_factory.registry.database import create_registry, session_scope
from yolo_factory.registry.models import AnnotationExport, DatasetRelease, Task


def _write_release(root: Path, entries: list[dict], classes: list[str]) -> None:
    root.mkdir(parents=True)
    (root / "data.yaml").write_text(
        yaml.safe_dump({
            "names": classes,
            "nc": len(classes),
            "path": ".",
            "train": "train/images",
            "val": "val/images",
            "test": "test/images",
        }),
        encoding="utf-8",
    )
    samples = []
    for entry in entries:
        split = entry["split"]
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        labels = root / split / "labels"
        labels.mkdir(parents=True, exist_ok=True)
        stem = Path(entry["name"]).stem
        (labels / f"{stem}.txt").write_text(entry.get("label", ""), encoding="utf-8")
        samples.append({
            "frame_id": entry.get("frame_id", f"frame-{stem}"),
            "image_name": entry["name"],
            "image_sha256": entry.get("image_sha", f"sha-{entry['name']}"),
            "label_sha256": entry.get("label_sha", f"label-sha-{entry['name']}-{len(entry.get('label', ''))}"),
            "source_group": entry.get("source_group", f"group-{stem}"),
            "split": split,
            "assignment_reason": "test",
        })
    (root / "split-index.json").write_text(
        json.dumps({"schema_version": 1, "strategy": "test", "samples": samples}),
        encoding="utf-8",
    )


def _setup(tmp_path: Path) -> tuple[object, Path]:
    storage = tmp_path / "storage"
    registry = create_registry(tmp_path / "registry.db")
    with session_scope(registry) as session:
        session.add(Task(id="lights", task_type="detect", annotation_format="yolo-detect", classes_json=json.dumps(["slab", "crack"])))
    with session_scope(registry) as session:
        session.add(AnnotationExport(
            id="export-1", task_id="lights", provider_project="rf",
            provider_version="1", zip_path="exports/1.zip", sha256="a" * 64,
        ))
    return registry, storage


def _add_release(registry, release_id: str, version: str, path: str) -> None:
    with session_scope(registry) as session:
        session.add(DatasetRelease(
            id=release_id,
            task_id="lights",
            annotation_export_id="export-1",
            version=version,
            display_name="楼板",
            release_path=path,
            status="published",
        ))


def test_compare_reports_added_removed_and_changed(tmp_path: Path) -> None:
    registry, storage = _setup(tmp_path)
    _write_release(
        storage / "dataset-releases" / "lights" / "dataset-v1.0.0",
        [
            {"name": "a.jpg", "split": "train", "label": "0 0.5 0.5 0.2 0.2\n"},
            {"name": "b.jpg", "split": "val", "label": "0 0.1 0.1 0.2 0.2\n"},
            {"name": "c.jpg", "split": "test", "label": "1 0.5 0.5 0.1 0.1\n"},
            {"name": "old.jpg", "split": "train", "label": "0 0.4 0.4 0.1 0.1\n"},
        ],
        ["slab", "crack"],
    )
    _write_release(
        storage / "dataset-releases" / "lights" / "dataset-v1.1.0",
        [
            # Same label hash as base: unchanged.
            {"name": "a.jpg", "split": "train", "label": "0 0.5 0.5 0.2 0.2\n"},
            # New image bytes, same label.
            {"name": "b.jpg", "split": "val", "label": "0 0.1 0.1 0.2 0.2\n", "image_sha": "sha-b-new"},
            # Annotation edited: one extra box.
            {"name": "c.jpg", "split": "test", "label": "1 0.5 0.5 0.1 0.1\n0 0.2 0.2 0.1 0.1\n"},
            # Added image; old.jpg is gone.
            {"name": "d.jpg", "split": "train", "label": "0 0.3 0.3 0.1 0.1\n1 0.7 0.7 0.1 0.1\n"},
        ],
        ["slab", "crack"],
    )
    _add_release(registry, "dataset-lights-1.0.0", "1.0.0", "dataset-releases/lights/dataset-v1.0.0")
    _add_release(registry, "dataset-lights-1.1.0", "1.1.0", "dataset-releases/lights/dataset-v1.1.0")

    comparison = compare_dataset_releases(
        registry, storage, base_id="dataset-lights-1.0.0", target_id="dataset-lights-1.1.0"
    )

    assert comparison["summary"]["added"] == 1
    assert comparison["summary"]["removed"] == 1
    assert comparison["summary"]["image_changed"] == 1
    assert comparison["summary"]["label_changed"] == 1
    assert comparison["summary"]["unchanged"] == 1
    assert comparison["added"][0]["image_name"] == "d.jpg"
    assert comparison["removed"][0]["image_name"] == "old.jpg"
    assert comparison["image_changed"][0]["image_name"] == "b.jpg"
    assert comparison["label_changed"][0]["image_name"] == "c.jpg"

    by_id = {row["class_id"]: row for row in comparison["classes"]}
    assert by_id[0]["base_boxes"] == 3
    assert by_id[0]["target_boxes"] == 4
    assert by_id[0]["delta"] == 1
    assert by_id[1]["base_boxes"] == 1
    assert by_id[1]["target_boxes"] == 2


def test_compare_rejects_different_tasks(tmp_path: Path) -> None:
    registry, storage = _setup(tmp_path)
    _write_release(storage / "dataset-releases" / "lights" / "dataset-v1.0.0", [
        {"name": "a.jpg", "split": "train", "label": ""},
    ], ["slab"])
    _write_release(storage / "dataset-releases" / "lights" / "dataset-v1.1.0", [
        {"name": "a.jpg", "split": "train", "label": ""},
    ], ["slab"])
    _add_release(registry, "dataset-lights-1.0.0", "1.0.0", "dataset-releases/lights/dataset-v1.0.0")
    with session_scope(registry) as session:
        session.add(Task(id="other", task_type="detect", annotation_format="yolo-detect", classes_json=json.dumps(["x"])))
    with session_scope(registry) as session:
        session.add(DatasetRelease(
            id="dataset-other-1.0.0", task_id="other", annotation_export_id="export-1",
            version="1.0.0", display_name="other",
            release_path="dataset-releases/lights/dataset-v1.1.0", status="published",
        ))

    with pytest.raises(DatasetReleaseComparisonError) as error:
        compare_dataset_releases(
            registry, storage, base_id="dataset-lights-1.0.0", target_id="dataset-other-1.0.0"
        )
    assert "不同任务" in str(error.value)
