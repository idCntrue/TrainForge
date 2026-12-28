import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from yolo_factory.api.app import create_app
from yolo_factory.api import app as app_module
from yolo_factory.frames.selection import batch_lock


def _write_test_video(path: Path, fps: float = 10.0, frames: int = 20) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
    assert writer.isOpened()
    for index in range(frames):
        writer.write(np.full((48, 64, 3), index * 10, dtype=np.uint8))
    writer.release()


def _create_task(client: TestClient) -> None:
    response = client.post(
        "/api/tasks",
        json={"id": "inspection", "task_type": "detect", "classes": ["defect"]},
    )
    assert response.status_code == 201


def _wait_for_job(client: TestClient, job_id: str) -> dict:
    for _ in range(100):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in {"completed", "failed"}:
            return job
        time.sleep(0.02)
    raise AssertionError("video import job did not finish")


def test_uploads_multiple_videos_and_cleans_staging_directory(tmp_path: Path) -> None:
    storage = tmp_path / "storage"
    task_config_dir = tmp_path / "task-configs"
    with TestClient(
        create_app(
            storage_root=storage,
            task_config_dir=task_config_dir,
            training_engine="simulation",
        )
    ) as client:
        _create_task(client)
        (task_config_dir / "inspection.yaml").unlink()
        response = client.post(
            "/api/video-collections/upload",
            data={"task_id": "inspection", "collection_id": "upload-001"},
            files=[
                ("files", ("camera-1.mp4", b"video-one", "video/mp4")),
                ("files", ("camera-2.MOV", b"video-two", "video/quicktime")),
            ],
        )
        assert response.status_code == 202, response.text
        assert response.json()["uploaded_count"] == 2
        job = _wait_for_job(client, response.json()["job_id"])
        assert job["status"] == "completed", job

        collections = client.get("/api/video-collections").json()
        assert collections[0]["id"] == "upload-001"
        assert collections[0]["asset_count"] == 2

    staging_root = storage / "imports" / "video-uploads"
    assert not staging_root.exists() or list(staging_root.iterdir()) == []


def test_rejects_non_video_upload_without_leaving_staging_files(tmp_path: Path) -> None:
    storage = tmp_path / "storage"
    with TestClient(
        create_app(
            storage_root=storage,
            task_config_dir=tmp_path / "task-configs",
            training_engine="simulation",
        )
    ) as client:
        _create_task(client)
        response = client.post(
            "/api/video-collections/upload",
            data={"task_id": "inspection", "collection_id": "upload-invalid"},
            files=[("files", ("notes.txt", b"not-video", "text/plain"))],
        )

    assert response.status_code == 422
    assert "unsupported video extension" in response.json()["detail"]
    staging_root = storage / "imports" / "video-uploads"
    assert not staging_root.exists() or list(staging_root.iterdir()) == []


def test_upload_extracts_frames_with_custom_settings(tmp_path: Path, monkeypatch) -> None:
    video = tmp_path / "source.avi"
    _write_test_video(video)
    storage = tmp_path / "storage"
    original_extract = app_module.run_frame_extract
    def check_batch_is_locked(*args, **kwargs):
        lock = batch_lock(kwargs['storage_root'], kwargs['batch_id'])
        acquired = lock.acquire(blocking=False)
        if acquired:
            lock.release()
        assert not acquired
        return original_extract(*args, **kwargs)
    monkeypatch.setattr(app_module, 'run_frame_extract', check_batch_is_locked)
    task_config_dir = tmp_path / "task-configs"
    with TestClient(
        create_app(
            storage_root=storage,
            task_config_dir=task_config_dir,
            training_engine="simulation",
        )
    ) as client:
        _create_task(client)
        (task_config_dir / "inspection.yaml").unlink()
        response = client.post(
            "/api/video-collections/upload",
            data={
                "task_id": "inspection",
                "collection_id": "upload-extract",
                "extract": "true",
                "batch_id": "frames-test",
                "interval": "0.5",
                "quality": "90",
                "start_seconds": "0.5",
                "end_seconds": "1.1",
                "max_frames": "2",
            },
            files=[("files", ("source.avi", video.read_bytes(), "video/x-msvideo"))],
        )
        assert response.status_code == 202, response.text
        assert response.json()["batch_id"] == "frames-test"
        job = _wait_for_job(client, response.json()["job_id"])
        assert job["status"] == "completed", job

        contents = client.get("/api/video-collections/upload-extract/contents").json()
        assert len(contents["batches"]) == 1
        batch = contents["batches"][0]
        assert batch["id"] == "frames-test"
        assert batch["frame_total"] == 2
        assert batch["interval_seconds"] == 0.5
        assert batch["jpeg_quality"] == 90
        assert batch["start_seconds"] == 0.5
        assert batch["end_seconds"] == 1.1
        assert batch["max_frames"] == 2

        ok, image = cv2.imencode('.jpg', np.zeros((16, 16, 3), dtype=np.uint8))
        assert ok
        appended = client.post('/api/frame-batches/frames-test/images', files=[('files', ('extra.jpg', image.tobytes(), 'image/jpeg'))])
        assert appended.status_code == 201, appended.text
        regenerated = client.post('/api/frame-batches', json={'collection_id': 'upload-extract', 'batch_id': 'frames-regen', 'interval': 0.5, 'quality': 90})
        assert regenerated.status_code == 200, regenerated.text
        assert _wait_for_job(client, regenerated.json()['job_id'])['status'] == 'completed'

    manifest = storage / "frame-batches" / "inspection" / "frames-test" / "manifest.yaml"
    assert manifest.is_file()
    text = manifest.read_text(encoding="utf-8")
    assert "interval_seconds: 0.5" in text
    assert "max_frames: 2" in text


def test_upload_rejects_extraction_without_batch_id_or_bad_window(tmp_path: Path) -> None:
    storage = tmp_path / "storage"
    with TestClient(
        create_app(
            storage_root=storage,
            task_config_dir=tmp_path / "task-configs",
            training_engine="simulation",
        )
    ) as client:
        _create_task(client)
        files = [("files", ("camera.mp4", b"video-one", "video/mp4"))]
        missing_batch = client.post(
            "/api/video-collections/upload",
            data={"task_id": "inspection", "collection_id": "bad-1", "extract": "true"},
            files=files,
        )
        assert missing_batch.status_code == 422
        assert "batch_id" in missing_batch.json()["detail"]

        bad_window = client.post(
            "/api/video-collections/upload",
            data={
                "task_id": "inspection",
                "collection_id": "bad-2",
                "extract": "true",
                "batch_id": "frames-bad",
                "start_seconds": "10",
                "end_seconds": "5",
            },
            files=files,
        )
        assert bad_window.status_code == 422
        assert "end_seconds" in bad_window.json()["detail"]

    staging_root = storage / "imports" / "video-uploads"
    assert not staging_root.exists() or list(staging_root.iterdir()) == []


def test_server_directory_import_is_limited_to_imports_root(tmp_path: Path) -> None:
    storage = tmp_path / "storage"
    outside = tmp_path / "outside"
    outside.mkdir()
    task_config_dir = tmp_path / "task-configs"
    with TestClient(
        create_app(
            storage_root=storage,
            task_config_dir=task_config_dir,
            training_engine="simulation",
        )
    ) as client:
        _create_task(client)
        (task_config_dir / "inspection.yaml").unlink()
        response = client.post(
            "/api/video-collections",
            json={
                "task_id": "inspection",
                "collection_id": "outside-import",
                "source_dir": str(outside),
            },
        )

    assert response.status_code == 403
    assert response.json()["detail"] == "source directory must be inside the storage imports directory"
