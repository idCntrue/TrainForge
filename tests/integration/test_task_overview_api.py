import json
from pathlib import Path

from fastapi.testclient import TestClient

from yolo_factory.api.app import create_app
from yolo_factory.registry.database import create_registry, session_scope
from yolo_factory.registry.models import (
    AnnotationExport,
    AnnotationImageRecord,
    AnnotationShapeRecord,
    DatasetRelease,
    FrameAsset,
    FrameBatch,
    InferenceRunRecord,
    ModelVersionRecord,
    Task,
    TrainingRunRecord,
    VideoAsset,
    VideoCollection,
)


def _client(tmp_path: Path) -> tuple[TestClient, object]:
    storage = tmp_path / "storage"
    registry = create_registry(storage / "registry" / "factory.db")
    storage.joinpath("dataset-releases", "lights", "v1").mkdir(parents=True)

    with session_scope(registry) as session:
        session.add(Task(
            id="lights",
            task_type="detect",
            annotation_format="yolo-detect",
            classes_json=json.dumps(["red", "green"]),
        ))
        session.add(Task(
            id="signs",
            task_type="segment",
            annotation_format="yolo-seg",
            classes_json=json.dumps(["plate"]),
        ))
    with session_scope(registry) as session:
        session.add(VideoCollection(id="batch-1", task_id="lights"))
    with session_scope(registry) as session:
        session.add(VideoAsset(
            id="video-1",
            collection_id="batch-1",
            original_name="sample.mp4",
            stored_path="raw-videos/lights/sample.mp4",
            sha256="b" * 64,
            size_bytes=2048,
        ))
    with session_scope(registry) as session:
        session.add(FrameBatch(id="frames-1", collection_id="batch-1", manifest_path="frames/manifest.json"))
    with session_scope(registry) as session:
        session.add(FrameAsset(
            id="frame-1",
            batch_id="frames-1",
            video_id="video-1",
            stored_path="frames/1.jpg",
            sha256="c" * 64,
            timestamp_ms=0,
            frame_index=0,
            status="selected",
        ))
    with session_scope(registry) as session:
        session.add(AnnotationImageRecord(
            frame_id="frame-1",
            task_id="lights",
            image_path="frames/1.jpg",
            width=640,
            height=480,
            status="annotated",
        ))
    with session_scope(registry) as session:
        session.add(AnnotationShapeRecord(
            id="shape-1",
            frame_id="frame-1",
            class_id=0,
            class_name="red",
            shape_type="bbox",
            coordinates_json=json.dumps([1, 2, 3, 4]),
            source="manual",
            status="confirmed",
        ))
    with session_scope(registry) as session:
        session.add(AnnotationExport(
            id="export-1",
            task_id="lights",
            provider_project="rf-lights",
            provider_version="1",
            zip_path="annotation-exports/lights/export-1.zip",
            sha256="d" * 64,
        ))
    with session_scope(registry) as session:
        session.add(DatasetRelease(
            id="release-1",
            task_id="lights",
            annotation_export_id="export-1",
            version="1.0.0",
            release_path="dataset-releases/lights/v1",
            status="published",
        ))
    with session_scope(registry) as session:
        session.add(TrainingRunRecord(
            id="run-1",
            name="训练一",
            task_type="detect",
            dataset_release_id="release-1",
            base_model="yolo26n.pt",
            config_json="{}",
            status="running",
            progress=0.4,
        ))
    with session_scope(registry) as session:
        session.add(ModelVersionRecord(
            id="model-1",
            name="lights",
            version="1",
            task_type="detect",
            training_run_id="run-1",
            dataset_release_id="release-1",
            config_json="{}",
            status="published",
        ))
    with session_scope(registry) as session:
        session.add(InferenceRunRecord(
            id="infer-1",
            model_version_id="model-1",
            mode="image",
            runtime="pt",
            config_json="{}",
            status="completed",
            message="done",
        ))
    client = TestClient(create_app(storage_root=storage))
    return client, registry


def test_task_overview_rolls_up_downstream_usage(tmp_path: Path) -> None:
    client, _ = _client(tmp_path)
    response = client.get("/api/tasks/overview")
    assert response.status_code == 200
    tasks = {task["id"]: task for task in response.json()}

    lights = tasks["lights"]
    assert lights["classes"] == ["red", "green"]
    usage = lights["usage"]
    assert usage["image_total"] == 1
    assert usage["image_annotated"] == 1
    assert usage["image_pending"] == 0
    assert usage["class_shape_counts"] == {"red": 1}
    assert usage["collections"] == 1
    assert usage["video_assets"] == 1
    assert usage["video_bytes"] == 2048
    assert usage["dataset_releases"] == 1
    assert usage["recent_releases"][0]["id"] == "release-1"
    assert usage["training_runs"] == 1
    assert usage["active_training_runs"] == 1
    assert usage["models"] == 1
    assert usage["published_models"] == 1
    assert usage["inference_runs"] == 1
    assert usage["last_activity_at"] is not None

    signs = tasks["signs"]
    assert signs["usage"]["image_total"] == 0
    assert signs["usage"]["collections"] == 0
    assert signs["usage"]["training_runs"] == 0
    assert signs["usage"]["recent_releases"] == []
    assert signs["usage"]["last_activity_at"] is not None  # task creation itself


def test_task_overview_ignores_rejected_shapes(tmp_path: Path) -> None:
    client, registry = _client(tmp_path)
    with session_scope(registry) as session:
        session.add(AnnotationShapeRecord(
            id="shape-rejected",
            frame_id="frame-1",
            class_id=1,
            class_name="green",
            shape_type="bbox",
            coordinates_json=json.dumps([5, 6, 7, 8]),
            source="manual",
            status="rejected",
        ))

    usage = {task["id"]: task["usage"] for task in client.get("/api/tasks/overview").json()}
    assert usage["lights"]["class_shape_counts"] == {"red": 1}
