import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from yolo_factory.api.app import create_app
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


def _storage(tmp_path: Path) -> Path:
    storage = tmp_path / "storage"
    registry = create_registry(storage / "registry" / "factory.db")
    with session_scope(registry) as session:
        session.add(Task(id="inspection", task_type="detect", annotation_format="yolo-detect", classes_json=json.dumps(["door"])))
        session.add(VideoCollection(id="collection", task_id="inspection"))
    with session_scope(registry) as session:
        session.add(VideoAsset(id="video", collection_id="collection", original_name="video.mp4", stored_path="raw/video.mp4", sha256="a" * 64, size_bytes=1))
        session.add(FrameBatch(id="batch", collection_id="collection", manifest_path="frames/manifest.yaml"))
    for index, frame_id in enumerate(("frame-clean", "frame-duplicate")):
        image_path = storage / "frames" / f"{frame_id}.jpg"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (640, 480), "white").save(image_path)
        with session_scope(registry) as session:
            session.add(FrameAsset(id=frame_id, batch_id="batch", video_id="video", stored_path=str(image_path), sha256=f"{index:064d}", timestamp_ms=index, frame_index=index, status="selected"))
        with session_scope(registry) as session:
            session.add(AnnotationImageRecord(frame_id=frame_id, task_id="inspection", image_path=str(image_path), width=640, height=480, status="annotated", revision=1))
    with session_scope(registry) as session:
        session.add(AnnotationShapeRecord(id="clean-1", frame_id="frame-clean", class_id=0, class_name="door", shape_type="box", coordinates_json=json.dumps([0.5, 0.5, 0.2, 0.2]), source="manual"))
        session.add(AnnotationShapeRecord(id="dup-1", frame_id="frame-duplicate", class_id=0, class_name="door", shape_type="box", coordinates_json=json.dumps([0.5, 0.5, 0.3, 0.3]), source="manual"))
        session.add(AnnotationShapeRecord(id="dup-2", frame_id="frame-duplicate", class_id=0, class_name="door", shape_type="box", coordinates_json=json.dumps([0.5, 0.5, 0.3, 0.3]), source="manual"))
    return storage


def test_annotation_quality_reports_issues_without_mutating(tmp_path: Path) -> None:
    storage = _storage(tmp_path)

    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        response = client.get("/api/annotation-quality", params={"task_id": "inspection"})
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["scanned_images"] == 2
        assert payload["scanned_shapes"] == 3
        assert payload["images_with_issues"] == 1
        assert payload["error_count"] == 1
        assert payload["code_counts"] == {"duplicate_box": 1}
        issue = payload["issues"][0]
        assert issue["frame_id"] == "frame-duplicate"
        assert issue["shape_id"] == "dup-1"
        assert issue["source_name"] == "video.mp4"
        assert payload["truncated"] is False

        # Read-only: running the report leaves the annotation queue untouched.
        queue = client.get("/api/annotation-images", params={"task_id": "inspection"}).json()
        assert queue["total"] == 2
        assert [item["shape_count"] for item in queue["items"]] == [1, 2]


def test_annotation_quality_unknown_task_returns_404(tmp_path: Path) -> None:
    storage = _storage(tmp_path)
    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        response = client.get("/api/annotation-quality", params={"task_id": "missing"})
    assert response.status_code == 404
