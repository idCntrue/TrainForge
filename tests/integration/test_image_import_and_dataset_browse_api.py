import json
import io
import os
import time
from pathlib import Path

import yaml
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy.orm import Session
from starlette.datastructures import UploadFile

from yolo_factory.api.app import create_app
from yolo_factory.frames.selection import batch_lock
from yolo_factory.registry.database import create_registry, session_scope
from yolo_factory.registry.models import AnnotationExport, DatasetRelease, FrameAsset, FrameBatch, Task, VideoAsset, VideoCollection
from yolo_factory.storage.objects import LocalObjectStorage


def _image_bytes(image_format: str = "JPEG") -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (64, 48), "white").save(stream, format=image_format)
    return stream.getvalue()


def test_image_import_and_append_report_invalid_files_without_persisting_them(tmp_path: Path, monkeypatch) -> None:
    storage = tmp_path / "storage"
    registry = create_registry(storage / "registry" / "factory.db")
    with session_scope(registry) as session:
        session.add(Task(id="inspection", task_type="detect", annotation_format="yolo-detect", classes_json='["defect"]'))
    original_read = UploadFile.read

    async def sometimes_unreadable(upload, *args, **kwargs):
        if upload.filename == 'read-fail.jpg':
            raise OSError('read failed')
        return await original_read(upload, *args, **kwargs)

    monkeypatch.setattr(UploadFile, 'read', sometimes_unreadable)
    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        files = [
            ("files", ("good.jpg", _image_bytes(), "image/jpeg")),
            ("files", ("good.png", _image_bytes("PNG"), "image/png")),
            ("files", ("empty.jpg", b"", "image/jpeg")),
            ("files", ("bad.jpg", b"not an image", "image/jpeg")),
            ("files", ("truncated.jpg", _image_bytes()[:-20], "image/jpeg")),
            ("files", ("fake.jpg", _image_bytes("PNG"), "image/jpeg")),
            ("files", ("unknown.gif", b"x", "image/gif")),
            ("files", ("read-fail.jpg", _image_bytes(), "image/jpeg")),
        ]
        response = client.post('/api/image-imports', data={'task_id': 'inspection', 'batch_id': 'validation'}, files=files)
        assert response.status_code == 201, response.text
        assert response.json()['imported_count'] == 2
        assert {failure['filename'] for failure in response.json()['failures']} == {'empty.jpg', 'bad.jpg', 'truncated.jpg', 'fake.jpg', 'unknown.gif', 'read-fail.jpg'}
        assert all(failure['reason'] for failure in response.json()['failures'])
        appended = client.post('/api/frame-batches/validation/images', files=files)
        assert appended.status_code == 201, appended.text
        assert appended.json()['imported_count'] == 2
        assert len(appended.json()['failures']) == 6
        manifest_path = storage / 'frame-batches' / 'inspection' / 'validation' / 'manifest.json'
        before = manifest_path.read_bytes()
        invalid = [('files', ('empty.jpg', b'', 'image/jpeg')), ('files', ('bad.jpg', b'no', 'image/jpeg'))]
        all_bad_append = client.post('/api/frame-batches/validation/images', files=invalid)
        assert all_bad_append.status_code == 422
        assert all_bad_append.json()['detail']['code'] == 'image_validation_failed'
        assert len(all_bad_append.json()['detail']['failures']) == 2
        assert manifest_path.read_bytes() == before
        all_bad_create = client.post('/api/image-imports', data={'task_id': 'inspection', 'batch_id': 'bad-only'}, files=invalid)
        assert all_bad_create.status_code == 422
        assert len(all_bad_create.json()['detail']['failures']) == 2
        assert not (storage / 'frame-batches' / 'inspection' / 'bad-only').exists()
    with session_scope(registry) as session:
        assert session.query(FrameAsset).count() == 4
        assert session.get(FrameBatch, 'bad-only') is None
    stored = [path for path in (storage / 'frame-batches' / 'inspection' / 'validation').rglob('*') if path.is_file() and path.name != 'manifest.json']
    assert len(stored) == 4


def test_uploads_images_into_annotation_queue_and_browses_release_images(tmp_path: Path) -> None:
    storage = tmp_path / "storage"
    registry = create_registry(storage / "registry" / "factory.db")
    release_root = storage / "dataset-releases" / "lights" / "v1"
    release_image = release_root / "images" / "train" / "sample.jpg"
    release_image.parent.mkdir(parents=True)
    release_image.write_bytes(b"release-image")
    with session_scope(registry) as session:
        session.add(Task(id="lights", task_type="detect", annotation_format="yolo-detect", classes_json=json.dumps(["light"])))
    with session_scope(registry) as session:
        session.add(AnnotationExport(id="export-1", task_id="lights", provider_project="native", provider_version="1", zip_path="annotations.zip", sha256="a" * 64))
    with session_scope(registry) as session:
        session.add(DatasetRelease(id="release-1", task_id="lights", annotation_export_id="export-1", version="1.0.0", release_path=release_root.relative_to(storage).as_posix(), status="published"))

    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        uploaded = client.post(
            "/api/image-imports",
            data={"task_id": "lights", "batch_id": "uploaded-images"},
            files=[("files", ("one.jpg", _image_bytes(), "image/jpeg")), ("files", ("two.png", _image_bytes("PNG"), "image/png"))],
        )
        images = client.get("/api/dataset-releases/release-1/images")
        content = client.get("/api/dataset-releases/release-1/images/content", params={"path": "images/train/sample.jpg"})

    assert uploaded.status_code == 201
    assert uploaded.json()["imported_count"] == 2
    assert all(item["status"] == "selected" for item in uploaded.json()["frames"])
    assert images.json() == [{"path": "images/train/sample.jpg", "name": "sample.jpg", "size_bytes": 13}]
    assert content.content == b"release-image"


def test_paginates_frames_and_bulk_updates_all_matching_except_exclusions(tmp_path: Path) -> None:
    storage = tmp_path / "storage"
    registry = create_registry(storage / "registry" / "factory.db")
    with session_scope(registry) as session:
        session.add(Task(id="inspection", task_type="detect", annotation_format="yolo-detect", classes_json=json.dumps(["defect"])))

    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        uploaded = client.post(
            "/api/image-imports",
            data={"task_id": "inspection", "batch_id": "bulk-images"},
            files=[("files", (f"image-{index}.jpg", _image_bytes(), "image/jpeg")) for index in range(3)],
        ).json()
        first_id = uploaded["frames"][0]["id"]

        page = client.get("/api/frame-batches/bulk-images/frames", params={"page": 2, "page_size": 1, "status": "selected"})
        assert page.status_code == 200
        assert page.json()["page"] == 2
        assert page.json()["total"] == 3
        assert len(page.json()["items"]) == 1
        assert page.json()["status_counts"]["selected"] == 3

        bulk = client.post("/api/frame-batches/bulk-images/bulk-selection", json={
            "selection": {"mode": "all_matching", "status": "selected", "search": "", "excluded_ids": [first_id]},
            "target_status": "rejected/other",
        })
        assert bulk.status_code == 202
        assert bulk.json()["affected_count"] == 2
        job_id = bulk.json()["job_id"]
        for _ in range(100):
            job = client.get(f"/api/jobs/{job_id}").json()
            if job["status"] in {"completed", "failed"}:
                break
            time.sleep(0.02)
        assert job["status"] == "completed", job
        from sqlalchemy import select
        from yolo_factory.auth.models import AuditEvent
        with session_scope(registry) as session:
            event = session.scalar(select(AuditEvent).where(AuditEvent.action == 'frame.bulk_reject', AuditEvent.target_id == 'bulk-images'))
            assert event is not None
            assert json.loads(event.detail_json)['job_id'] == job_id

        refreshed = client.get("/api/frame-batches/bulk-images/frames", params={"page": 1, "page_size": 10}).json()
        assert refreshed["status_counts"]["selected"] == 1
        assert refreshed["status_counts"]["rejected"] == 2


def test_appends_images_and_manages_seven_day_recycle_bin(tmp_path: Path) -> None:
    storage = tmp_path / "storage"
    registry = create_registry(storage / "registry" / "factory.db")
    with session_scope(registry) as session:
        session.add(Task(id="inspection", task_type="detect", annotation_format="yolo-detect", classes_json='["defect"]'))

    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        created = client.post(
            "/api/image-imports",
            data={"task_id": "inspection", "batch_id": "append-images"},
            files=[("files", ("one.jpg", _image_bytes(), "image/jpeg"))],
        )
        appended = client.post(
            "/api/frame-batches/append-images/images",
            files=[
                ("files", ("duplicate.jpg", _image_bytes(), "image/jpeg")),
                ("files", ("two.jpg", _image_bytes(), "image/jpeg")),
            ],
        )
        manifest = json.loads((storage / "frame-batches/inspection/append-images/manifest.json").read_text(encoding="utf-8"))
        page = client.get("/api/frame-batches/append-images/frames").json()
        second_id = next(item["id"] for item in page["items"] if "two.jpg" in item["filename"])

        trashed = client.post(
            "/api/frame-batches/append-images/frames/trash",
            json={"mode": "explicit", "ids": [second_id], "request_id": "trash-request-1"},
        )
        active = client.get("/api/frame-batches/append-images/frames").json()
        recycle = client.get("/api/recycle-bin/frames").json()
        restored = client.post(
            "/api/recycle-bin/frames/restore",
            json={"ids": [second_id], "request_id": "restore-request-1"},
        )
        client.post(
            "/api/frame-batches/append-images/frames/trash",
            json={"mode": "explicit", "ids": [second_id], "request_id": "trash-request-2"},
        )
        purged = client.request(
            "DELETE", "/api/recycle-bin/frames",
            json={"ids": [second_id], "request_id": "purge-request-1", "confirm_count": 1},
        )

    assert created.status_code == 201
    assert appended.status_code == 201
    assert appended.json()["imported_count"] == 2
    assert {frame["status"] for frame in appended.json()["frames"]} == {"candidate"}
    assert all("/candidates/" in frame["stored_path"] for frame in appended.json()["frames"])
    assert page["status_counts"]["candidate"] == 2
    assert page["status_counts"]["selected"] == 1
    assert len(manifest["frames"]) == 3
    assert any("two.jpg" in item["filename"] for item in manifest["frames"])
    assert trashed.status_code == 200
    assert active["total"] == 2
    assert recycle["total"] == 1
    assert recycle["items"][0]["batch_id"] == "append-images"
    assert restored.json()["affected_count"] == 1
    assert purged.status_code == 200
    assert purged.json()["deleted_count"] == 1
    from sqlalchemy import select
    from yolo_factory.auth.models import AuditEvent
    with session_scope(registry) as session:
        events = list(session.scalars(select(AuditEvent).where(AuditEvent.target_id.in_(['append-images', second_id]))))
        actions = {event.action for event in events}
        assert {'batch.image_import', 'batch.append_images', 'frame.trash', 'frame.restore', 'frame.delete'} <= actions
        assert all(event.actor_username == 'system' for event in events)


def test_trashes_selection_by_filename_across_pages(tmp_path: Path) -> None:
    storage = tmp_path / "storage"
    registry = create_registry(storage / "registry" / "factory.db")
    with session_scope(registry) as session:
        session.add(Task(id="inspection", task_type="detect", annotation_format="yolo-detect", classes_json='["defect"]'))

    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        uploaded = client.post(
            "/api/image-imports",
            data={"task_id": "inspection", "batch_id": "paged-trash"},
            files=[("files", (f"image-{index}.jpg", _image_bytes(), "image/jpeg")) for index in range(3)],
        ).json()

        # The browser only ever holds the current page, but the selection carries
        # filenames from earlier pages; the server must resolve all of them.
        trashed = client.post(
            "/api/frame-batches/paged-trash/frames/trash",
            json={
                "mode": "explicit",
                "ids": [uploaded["frames"][0]["id"]],
                "names": [
                    uploaded["frames"][1]["filename"],
                    uploaded["frames"][2]["filename"],
                ],
                "request_id": "trash-request-paged",
            },
        )
        remaining = client.get("/api/frame-batches/paged-trash/frames").json()

    assert trashed.status_code == 200, trashed.text
    assert trashed.json()["affected_count"] == 3
    assert remaining["total"] == 0


def test_selection_save_moves_png_and_webp_frames(tmp_path: Path) -> None:
    storage = tmp_path / "storage"
    registry = create_registry(storage / "registry" / "factory.db")
    with session_scope(registry) as session:
        session.add(Task(id="inspection", task_type="detect", annotation_format="yolo-detect", classes_json='["defect"]'))

    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        uploaded = client.post(
            "/api/image-imports",
            data={"task_id": "inspection", "batch_id": "mixed-formats"},
            files=[
                ("files", ("one.png", _image_bytes("PNG"), "image/png")),
                ("files", ("two.webp", _image_bytes("WEBP"), "image/webp")),
                ("files", ("three.jpg", _image_bytes(), "image/jpeg")),
            ],
        ).json()
        names = [frame["filename"] for frame in uploaded["frames"]]

        saved = client.post(
            "/api/frame-batches/mixed-formats/selection",
            json={"selections": {names[0]: "rejected/other", names[1]: "rejected/duplicate"}},
        )

    assert saved.status_code == 200, saved.text
    counts = saved.json()
    assert counts["selected"] == 1
    assert counts["rejected"] == 2
    batch_dir = storage / "frame-batches" / "inspection" / "mixed-formats"
    assert (batch_dir / "rejected" / "other" / names[0]).is_file()
    assert (batch_dir / "rejected" / "duplicate" / names[1]).is_file()
    assert (batch_dir / "selected" / names[2]).is_file()


def test_selection_ignores_orphans_repairs_paths_and_purges_current_file(tmp_path: Path) -> None:
    storage = tmp_path / "storage"
    registry = create_registry(storage / "registry" / "factory.db")
    with session_scope(registry) as session:
        session.add(Task(id="inspection", task_type="detect", annotation_format="yolo-detect", classes_json='["defect"]'))
    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        uploaded = client.post("/api/image-imports", data={"task_id": "inspection", "batch_id": "repair-batch"}, files=[("files", ("one.jpg", _image_bytes(), "image/jpeg")), ("files", ("two.jpg", _image_bytes(), "image/jpeg"))]).json()
        first, second = uploaded["frames"]
        batch = storage / "frame-batches/inspection/repair-batch"
        # Simulate an earlier interrupted move and an unrelated unregistered file.
        misplaced = batch / "rejected/duplicate" / first["filename"]
        misplaced.parent.mkdir(parents=True, exist_ok=True)
        (storage / first["stored_path"]).rename(misplaced)
        orphan = misplaced.parent / "orphan.jpg"
        orphan.write_bytes(b"orphan")
        selections = {second["filename"]: "rejected/duplicate"}
        with batch_lock(storage, "repair-batch"):
            busy = client.post("/api/frame-batches/repair-batch/selection", json={"selections": selections})
            assert busy.status_code == 409
        response = client.post("/api/frame-batches/repair-batch/selection", json={"selections": selections})
        assert response.status_code == 200, response.text
        assert response.json()["orphan_count"] == 1
        assert client.post("/api/frame-batches/repair-batch/selection", json={"selections": selections}).status_code == 200
        with session_scope(registry) as session:
            for frame in (first, second):
                row = session.get(FrameAsset, frame["id"])
                assert row.storage_key == row.stored_path
                assert (storage / row.stored_path).is_file()
        purged = client.post("/api/frame-batches/repair-batch/rejected-frames/purge", json={"confirm_count": 2, "request_id": "purge-consistency"})
        assert purged.status_code == 200, purged.text
        assert purged.json()["deleted_count"] == 2 and not purged.json()["failed_keys"]
        assert not misplaced.exists()
        assert not (batch / "rejected/duplicate" / second["filename"]).exists()
        assert orphan.is_file()


def test_append_images_rolls_back_files_and_database_if_manifest_write_fails(tmp_path: Path, monkeypatch) -> None:
    storage = tmp_path / "storage"
    registry = create_registry(storage / "registry" / "factory.db")
    with session_scope(registry) as session:
        session.add(Task(id="inspection", task_type="detect", annotation_format="yolo-detect", classes_json='["defect"]'))
    with TestClient(create_app(storage_root=storage, training_engine="simulation"), raise_server_exceptions=False) as client:
        result = client.post("/api/image-imports", data={"task_id": "inspection", "batch_id": "rollback-batch"}, files=[("files", ("old.jpg", _image_bytes(), "image/jpeg"))])
        assert result.status_code == 201
        batch_dir = storage / "frame-batches/inspection/rollback-batch"
        manifest = batch_dir / "manifest.json"
        before = manifest.read_bytes()
        replace = os.replace
        def fail_manifest(source, destination):
            if Path(destination).resolve() == manifest.resolve():
                raise OSError("manifest failure")
            return replace(source, destination)
        monkeypatch.setattr(os, "replace", fail_manifest)
        response = client.post("/api/frame-batches/rollback-batch/images", files=[("files", ("new.jpg", _image_bytes(), "image/jpeg"))])
        assert response.status_code == 500
        assert manifest.read_bytes() == before
        assert not list((batch_dir / "candidates").glob("*new.jpg"))
        with session_scope(registry) as session:
            assert session.query(FrameAsset).filter_by(batch_id="rollback-batch").count() == 1


def test_initial_image_import_rolls_back_all_records_if_frame_insert_fails(tmp_path: Path, monkeypatch) -> None:
    storage = tmp_path / "storage"
    registry = create_registry(storage / "registry" / "factory.db")
    with session_scope(registry) as session:
        session.add(Task(id="inspection", task_type="detect", annotation_format="yolo-detect", classes_json='["defect"]'))
    original_add_all = Session.add_all
    def fail_frames(session, objects):
        objects = list(objects)
        if any(isinstance(obj, FrameAsset) for obj in objects):
            raise RuntimeError("injected frame failure")
        return original_add_all(session, objects)
    with TestClient(create_app(storage_root=storage, training_engine="simulation"), raise_server_exceptions=False) as client:
        monkeypatch.setattr(Session, "add_all", fail_frames)
        response = client.post("/api/image-imports", data={"task_id": "inspection", "batch_id": "failed-batch"}, files=[("files", ("one.jpg", _image_bytes(), "image/jpeg"))])
        assert response.status_code == 500
    with session_scope(registry) as session:
        assert session.get(FrameBatch, "failed-batch") is None
        assert session.get(VideoCollection, "image-import-failed-batch") is None
    assert not (storage / "frame-batches/inspection/failed-batch").exists()


def test_appends_images_to_video_batch_without_rewriting_video_manifest(tmp_path: Path) -> None:
    storage = tmp_path / "storage"
    manifest_path = storage / "frame-batches" / "inspection" / "video-batch" / "manifest.yaml"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(yaml.safe_dump({
        "task_id": "inspection",
        "batch_id": "video-batch",
        "source": "video-extraction",
        "interval": 1.0,
        "quality": 95,
        "frames": [{"id": "video-frame", "video_id": "source-video"}],
    }), encoding="utf-8")
    registry = create_registry(storage / "registry" / "factory.db")
    with session_scope(registry) as session:
        session.add(Task(id="inspection", task_type="detect", annotation_format="yolo-detect", classes_json='["defect"]'))
        session.add(VideoCollection(id="camera-import", task_id="inspection"))
    with session_scope(registry) as session:
        session.add(VideoAsset(id="source-video", collection_id="camera-import", original_name="camera.mp4", stored_path="raw/camera.mp4", sha256="a" * 64, size_bytes=100))
        session.add(FrameBatch(id="video-batch", collection_id="camera-import", manifest_path=manifest_path.relative_to(storage).as_posix()))
    with session_scope(registry) as session:
        session.add(FrameAsset(id="video-frame", batch_id="video-batch", video_id="source-video", stored_path="frames/video.jpg", sha256="b" * 64, timestamp_ms=1000, frame_index=0, status="selected"))

    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        response = client.post(
            "/api/frame-batches/video-batch/images",
            files=[("files", ("manual.jpg", _image_bytes(), "image/jpeg"))],
        )

    assert response.status_code == 201, response.text
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    assert manifest["source"] == "video-extraction"
    assert manifest["interval"] == 1.0
    assert manifest["quality"] == 95
    assert manifest["frames"] == [{"id": "video-frame", "video_id": "source-video"}]
    assert manifest["appended_images"][0]["source"] == "manual-upload"
    with session_scope(registry) as session:
        original = session.get(FrameAsset, "video-frame")
        appended = next(frame for frame in session.query(FrameAsset).filter(FrameAsset.id != "video-frame"))
        assert original.video_id == "source-video"
        assert appended.video_id.startswith("image-source-")
        assert appended.video_id != original.video_id
        assert appended.status == "candidate"
        assert "/candidates/" in appended.stored_path


def test_appended_images_are_persisted_before_the_next_file_is_read(tmp_path: Path, monkeypatch) -> None:
    storage = tmp_path / "storage"
    registry = create_registry(storage / "registry" / "factory.db")
    manifest_path = storage / "frame-batches" / "inspection" / "append-streaming" / "manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(json.dumps({
        "task_id": "inspection",
        "batch_id": "append-streaming",
        "source": "image-upload",
        "frames": [],
    }), encoding="utf-8")
    with session_scope(registry) as session:
        session.add(Task(id="inspection", task_type="detect", annotation_format="yolo-detect", classes_json='["defect"]'))
        session.add(VideoCollection(id="image-import-append-streaming", task_id="inspection"))
    with session_scope(registry) as session:
        session.add(FrameBatch(
            id="append-streaming",
            collection_id="image-import-append-streaming",
            manifest_path=manifest_path.relative_to(storage).as_posix(),
        ))

    events: list[tuple[str, str]] = []
    original_read = UploadFile.read
    original_put_bytes = LocalObjectStorage.put_bytes

    async def tracked_read(upload: UploadFile, *args, **kwargs):
        events.append(("read", upload.filename or ""))
        return await original_read(upload, *args, **kwargs)

    def tracked_put_bytes(object_storage: LocalObjectStorage, key: str, content: bytes):
        events.append(("write", Path(key).name))
        return original_put_bytes(object_storage, key, content)

    monkeypatch.setattr(UploadFile, "read", tracked_read)
    monkeypatch.setattr(LocalObjectStorage, "put_bytes", tracked_put_bytes)

    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        response = client.post(
            "/api/frame-batches/append-streaming/images",
            files=[
                ("files", ("one.jpg", _image_bytes(), "image/jpeg")),
                ("files", ("two.jpg", _image_bytes(), "image/jpeg")),
                ("files", ("three.jpg", _image_bytes(), "image/jpeg")),
            ],
        )

    assert response.status_code == 201, response.text
    assert [event[0] for event in events] == ["read", "write", "read", "write", "read", "write"]


def test_syncs_appended_storage_key_images_into_annotation_queue(tmp_path: Path) -> None:
    storage = tmp_path / "storage"
    original_image = storage / "frame-batches" / "inspection" / "video-batch" / "selected" / "original.jpg"
    original_image.parent.mkdir(parents=True)
    original_image.write_bytes(_image_bytes())
    manifest_path = original_image.parents[1] / "manifest.yaml"
    manifest_path.write_text(yaml.safe_dump({
        "task_id": "inspection",
        "batch_id": "video-batch",
        "source": "video-extraction",
        "frames": [{"id": "video-frame", "video_id": "source-video"}],
    }), encoding="utf-8")
    registry = create_registry(storage / "registry" / "factory.db")
    with session_scope(registry) as session:
        session.add(Task(id="inspection", task_type="detect", annotation_format="yolo-detect", classes_json='["defect"]'))
        session.add(VideoCollection(id="camera-import", task_id="inspection"))
    with session_scope(registry) as session:
        session.add(VideoAsset(id="source-video", collection_id="camera-import", original_name="camera.mp4", stored_path="raw/camera.mp4", sha256="a" * 64, size_bytes=100))
        session.add(FrameBatch(id="video-batch", collection_id="camera-import", manifest_path=manifest_path.relative_to(storage).as_posix()))
    with session_scope(registry) as session:
        session.add(FrameAsset(id="video-frame", batch_id="video-batch", video_id="source-video", stored_path=str(original_image.resolve()), sha256="b" * 64, timestamp_ms=1000, frame_index=0, status="selected"))

    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        appended = client.post(
            "/api/frame-batches/video-batch/images",
            files=[("files", ("追加图片.jpg", _image_bytes(), "image/jpeg"))],
        )
        initial_sync = client.post("/api/annotation-images/sync", json={"task_id": "inspection"})
        candidates = client.get(
            "/api/frame-batches/video-batch/frames",
            params={"status": "candidate"},
        ).json()
        selection = client.post(
            "/api/frame-batches/video-batch/bulk-selection",
            json={
                "selection": {"mode": "explicit", "ids": [candidates["items"][0]["id"]]},
                "target_status": "selected",
            },
        )
        for _ in range(100):
            job = client.get(f"/api/jobs/{selection.json()['job_id']}").json()
            if job["status"] in {"completed", "failed"}:
                break
            time.sleep(0.01)
        synced = client.post("/api/annotation-images/sync", json={"task_id": "inspection"})
        queue = client.get("/api/annotation-images", params={"task_id": "inspection"})

        assert appended.status_code == 201, appended.text
        assert initial_sync.json() == {"synced_count": 1, "total_count": 1}
        assert candidates["total"] == 1
        assert selection.status_code == 202, selection.text
        assert job["status"] == "completed", job
        assert synced.status_code == 200, synced.text
        assert synced.json() == {"synced_count": 1, "total_count": 2}
        assert queue.json()["total"] == 2
        with session_scope(registry) as session:
            moved = session.get(FrameAsset, candidates["items"][0]["id"])
            assert moved.storage_key == moved.stored_path
            assert "/selected/" in moved.stored_path
            assert (storage / moved.stored_path).is_file()
        for item in queue.json()["items"]:
            content = client.get(f"/api/annotation-images/{item['frame_id']}/content")
            assert content.status_code == 200
            assert content.content == _image_bytes()
