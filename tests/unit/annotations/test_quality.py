import json
from pathlib import Path

import pytest

from yolo_factory.annotations.quality import (
    DUPLICATE_IOU_THRESHOLD,
    analyze_annotation_quality,
)
from yolo_factory.registry.database import create_registry, session_scope
from yolo_factory.registry.models import (
    AnnotationImageRecord,
    AnnotationShapeRecord,
    FrameAsset,
    FrameBatch,
    Task,
    VideoAsset,
    VideoCollection,
)


def _registry(tmp_path: Path):
    registry = create_registry(tmp_path / "factory.db")
    with session_scope(registry) as session:
        session.add(Task(id="inspection", task_type="detect", annotation_format="yolo-detect", classes_json=json.dumps(["door", "sign"])))
        session.add(VideoCollection(id="collection", task_id="inspection"))
    with session_scope(registry) as session:
        session.add(VideoAsset(id="video", collection_id="collection", original_name="source.mp4", stored_path="raw/source.mp4", sha256="a" * 64, size_bytes=10))
        session.add(FrameBatch(id="batch", collection_id="collection", manifest_path="batch/manifest.yaml"))
    return registry


def _add_frame(registry, frame_id: str, shapes: list[dict], *, frame_index: int = 0, status: str = "active") -> None:
    with session_scope(registry) as session:
        session.add(FrameAsset(
            id=frame_id, batch_id="batch", video_id="video",
            stored_path=f"frames/{frame_id}.jpg", sha256=f"{frame_index:064d}",
            timestamp_ms=frame_index, frame_index=frame_index, status="selected",
            lifecycle_status=status,
        ))
    with session_scope(registry) as session:
        session.add(AnnotationImageRecord(
            frame_id=frame_id, task_id="inspection", image_path=f"frames/{frame_id}.jpg",
            width=640, height=480, status="annotated", revision=len(shapes),
        ))
    with session_scope(registry) as session:
        for index, shape in enumerate(shapes):
            session.add(AnnotationShapeRecord(
                id=shape.get("id", f"{frame_id}-shape-{index}"),
                frame_id=frame_id,
                class_id=shape.get("class_id", 0),
                class_name=shape.get("class_name", "door"),
                shape_type=shape.get("shape_type", "box"),
                coordinates_json=json.dumps(shape.get("coordinates", [0.5, 0.5, 0.2, 0.2])),
                source=shape.get("source", "manual"),
                status=shape.get("status", "confirmed"),
                confidence=shape.get("confidence"),
            ))


def _codes(report) -> list[str]:
    return [issue["code"] for issue in report.issues]


def test_flags_duplicate_same_class_boxes(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    _add_frame(registry, "frame-1", [
        {"coordinates": [0.5, 0.5, 0.4, 0.4]},
        {"coordinates": [0.5, 0.5, 0.4, 0.4]},
        {"coordinates": [0.1, 0.1, 0.1, 0.1]},
    ])

    report = analyze_annotation_quality(registry, task_id="inspection")

    assert report.scanned_images == 1
    assert report.scanned_shapes == 3
    assert report.error_count == 1
    duplicate = next(issue for issue in report.issues if issue["code"] == "duplicate_box")
    assert duplicate["severity"] == "error"
    assert (duplicate["object_number"], duplicate["related_object_number"]) == (1, 2)
    assert duplicate["frame_id"] == "frame-1"
    assert "IoU" in duplicate["message"]


def test_flags_cross_class_overlap_as_warning(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    _add_frame(registry, "frame-1", [
        {"coordinates": [0.5, 0.5, 0.4, 0.4], "class_id": 0, "class_name": "door"},
        {"coordinates": [0.5, 0.5, 0.4, 0.4], "class_id": 1, "class_name": "sign"},
    ])

    report = analyze_annotation_quality(registry, task_id="inspection")

    assert _codes(report) == ["cross_class_overlap"]
    issue = report.issues[0]
    assert issue["severity"] == "warning"
    assert issue["class_name"] == "door"
    assert "sign" in issue["message"]


def test_flags_tiny_and_huge_boxes(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    _add_frame(registry, "frame-1", [
        {"coordinates": [0.5, 0.5, 0.01, 0.01]},
        {"coordinates": [0.5, 0.5, 0.98, 0.98]},
    ])

    report = analyze_annotation_quality(registry, task_id="inspection")

    assert sorted(_codes(report)) == ["huge_shape", "tiny_shape"]


def test_flags_low_confidence_drafts_only_when_unconfirmed(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    _add_frame(registry, "frame-1", [
        {"coordinates": [0.2, 0.2, 0.1, 0.1], "status": "draft", "confidence": 0.31},
        {"coordinates": [0.7, 0.7, 0.1, 0.1], "status": "confirmed", "confidence": 0.31},
    ])

    report = analyze_annotation_quality(registry, task_id="inspection")

    assert _codes(report) == ["low_confidence_draft"]
    assert report.issues[0]["severity"] == "warning"


def test_flags_out_of_bounds_and_degenerate_legacy_boxes(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    _add_frame(registry, "frame-1", [
        {"coordinates": [0.95, 0.5, 0.4, 0.2]},
        {"coordinates": [0.5, 0.5, 0.0, 0.2]},
    ])

    report = analyze_annotation_quality(registry, task_id="inspection")

    assert _codes(report) == ["out_of_bounds", "degenerate_box"]
    assert report.error_count == 2


def test_clean_annotations_report_no_issues_and_skip_inactive_frames(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    _add_frame(registry, "frame-1", [{"coordinates": [0.5, 0.5, 0.2, 0.2]}])
    _add_frame(registry, "frame-deleted", [{"coordinates": [0.5, 0.5, 0.4, 0.4]}, {"coordinates": [0.5, 0.5, 0.4, 0.4]}], frame_index=1, status="deleted")

    report = analyze_annotation_quality(registry, task_id="inspection")

    assert report.scanned_images == 1
    assert report.issues == []
    assert report.error_count == 0


def test_rejects_unknown_task(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    with pytest.raises(KeyError):
        analyze_annotation_quality(registry, task_id="missing")


def test_caps_issue_list_and_flags_truncation(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    _add_frame(registry, "frame-1", [
        {"coordinates": [0.5, 0.5, 0.4, 0.4]},
        {"coordinates": [0.5, 0.5, 0.4, 0.4]},
        {"coordinates": [0.5, 0.5, 0.4, 0.4]},
        {"coordinates": [0.5, 0.5, 0.4, 0.4]},
    ])

    report = analyze_annotation_quality(registry, task_id="inspection", max_issues=2)

    assert len(report.issues) == 2
    assert report.truncated is True


def test_thresholds_match_documented_values() -> None:
    assert DUPLICATE_IOU_THRESHOLD == 0.90
