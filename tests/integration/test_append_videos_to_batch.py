import json
import hashlib
import subprocess
import sys
import time
import pytest
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from yolo_factory.api import app as app_module
from yolo_factory.api.app import create_app
from yolo_factory.common.hashing import sha256_file
from yolo_factory.frames.extractor import ExtractedFrame
from yolo_factory.frames.video_append import VideoAppendResult, append_videos_to_batch
from yolo_factory.frames.selection import sync_selection
from yolo_factory.registry.database import create_registry, session_scope
from yolo_factory.registry.models import (
    AnnotationImageRecord,
    FrameAsset,
    FrameBatch,
    Task,
    VideoAsset,
    VideoCollection,
)


def _arrange(tmp_path: Path):
    storage = tmp_path / "storage"
    registry = create_registry(storage / "registry" / "factory.db")
    manifest = storage / "frame-batches" / "inspection" / "batch-existing" / "manifest.yaml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(yaml.safe_dump({
        "task_id": "inspection",
        "batch_id": "batch-existing",
        "source": "video-extraction",
        "interval": 2.0,
        "frames": [{"id": "frame-old", "video_id": "video-old"}],
    }), encoding="utf-8")
    old_image = manifest.parent / "selected" / "old.jpg"
    old_image.parent.mkdir()
    old_image.write_bytes(b"old-image")

    with session_scope(registry) as session:
        session.add(Task(id="inspection", task_type="detect", annotation_format="yolo-detect", classes_json='["defect"]'))
        session.add(VideoCollection(id="collection-existing", task_id="inspection"))
    with session_scope(registry) as session:
        session.add(VideoAsset(
            id="video-old", collection_id="collection-existing", original_name="old.mp4",
            stored_path="raw-videos/inspection/collection-existing/videos/old.mp4",
            sha256="a" * 64, size_bytes=10,
        ))
        session.add(FrameBatch(
            id="batch-existing", collection_id="collection-existing",
            manifest_path=manifest.relative_to(storage).as_posix(),
        ))
    with session_scope(registry) as session:
        session.add(FrameAsset(
            id="frame-old", batch_id="batch-existing", video_id="video-old",
            stored_path=old_image.relative_to(storage).as_posix(), sha256=hashlib.sha256(b"old-image").hexdigest(),
            timestamp_ms=0, frame_index=0, status="selected",
        ))
    with session_scope(registry) as session:
        session.add(AnnotationImageRecord(
            frame_id="frame-old", task_id="inspection",
            image_path=str(old_image.resolve()), width=100, height=100,
            status="reviewed", revision=3,
        ))
    source = tmp_path / "uploads"
    source.mkdir()
    (source / "new.mp4").write_bytes(b"new-video")
    return storage, registry, source, manifest


def test_storage_repair_dry_run_and_apply_quarantines_orphans(tmp_path: Path) -> None:
    storage, registry, _, manifest = _arrange(tmp_path)
    batch = manifest.parent
    old = batch / "selected" / "old.jpg"
    actual = batch / "rejected" / "duplicate" / "old.jpg"
    actual.parent.mkdir(parents=True)
    old.rename(actual)
    orphan = actual.parent / "unregistered.jpg"
    orphan.write_bytes(b"orphan")
    script = Path(__file__).resolve().parents[2] / "scripts" / "repair-batch-storage.py"
    command = [sys.executable, str(script), "--storage-root", str(storage), "--db", str(storage / "registry/factory.db"), "--batch", "batch-existing"]
    dry = subprocess.run(command, check=True, capture_output=True, encoding="utf-8")
    result = json.loads(dry.stdout)["batches"][0]
    assert result["repairs"][0]["id"] == "frame-old"
    assert result["orphan_files"] == ["rejected/duplicate/unregistered.jpg"]
    assert orphan.exists() and actual.exists() and not (batch / "orphans").exists()
    applied = subprocess.run([*command, "--apply"], check=True, capture_output=True, encoding="utf-8")
    report = json.loads(applied.stdout)["batches"][0]
    assert not orphan.exists() and actual.exists()
    repair_manifest = storage / report["repair_manifest"]
    assert repair_manifest.is_file()
    assert (repair_manifest.parent / "rejected/duplicate/unregistered.jpg").read_bytes() == b"orphan"
    assert (batch / "selection-manifest.yaml").is_file()
    with session_scope(registry) as session:
        frame = session.get(FrameAsset, "frame-old")
        assert frame.stored_path == frame.storage_key == actual.relative_to(storage).as_posix()
        assert frame.status == "rejected" and frame.rejection_reason == "duplicate"


def test_failed_append_never_deletes_preexisting_id_on_insert_conflict(tmp_path: Path) -> None:
    storage, registry, source, manifest = _arrange(tmp_path)
    content = b"new-frame-collision"
    digest = hashlib.sha256(content).hexdigest()
    identity = hashlib.sha256(f"batch-existing:{digest}".encode()).hexdigest()[:32]
    existing_id = f"frame-{identity}"
    with session_scope(registry) as session:
        session.add(FrameAsset(id=existing_id, batch_id="batch-existing", video_id="video-old", stored_path=(manifest.parent / "selected/old.jpg").relative_to(storage).as_posix(), sha256="c" * 64, timestamp_ms=0, frame_index=3, status="selected"))
    def fake_extract(video_path, output_dir, collection_id, video_id, interval, quality, **options):
        output_dir.mkdir(parents=True, exist_ok=True)
        frame_path = output_dir / "new.jpg"
        frame_path.write_bytes(content)
        return [ExtractedFrame(path=frame_path, sha256=digest, source_video_sha256=sha256_file(video_path), timestamp_ms=0, frame_index=0, width=10, height=10)]
    with pytest.raises(Exception):
        append_videos_to_batch("batch-existing", source, storage, registry, interval=1.0, quality=90, extractor=fake_extract)
    with session_scope(registry) as session:
        assert session.get(FrameAsset, existing_id) is not None
        assert session.get(VideoAsset, "video-old") is not None
    assert (manifest.parent / "selected/old.jpg").is_file()


def test_appends_only_new_video_frames_and_preserves_existing_batch(tmp_path: Path) -> None:
    storage, registry, source, manifest = _arrange(tmp_path)

    def fake_extract(video_path, output_dir, collection_id, video_id, interval, quality, **options):
        frame_path = output_dir / f"{video_id}.jpg"
        frame_path.parent.mkdir(parents=True, exist_ok=True)
        frame_path.write_bytes(b"new-frame")
        return [ExtractedFrame(
            path=frame_path,
            sha256=sha256_file(frame_path),
            source_video_sha256=sha256_file(video_path),
            timestamp_ms=1000,
            frame_index=10,
            width=640,
            height=480,
        )]

    result = append_videos_to_batch(
        "batch-existing", source, storage, registry,
        interval=1.0, quality=90, extractor=fake_extract,
    )

    assert result.imported_video_count == 1
    assert result.duplicate_video_count == 0
    assert result.created_frame_count == 1
    with session_scope(registry) as session:
        frames = list(session.query(FrameAsset).order_by(FrameAsset.id))
        old = session.get(FrameAsset, "frame-old")
        annotation = session.get(AnnotationImageRecord, "frame-old")
        videos = list(session.query(VideoAsset).order_by(VideoAsset.id))
        new = next(frame for frame in frames if frame.id != "frame-old")
        assert old.status == "selected"
        assert annotation.status == "reviewed"
        assert annotation.revision == 3
        assert new.status == "candidate"
        assert not Path(new.stored_path).is_absolute()
        assert new.storage_key == new.stored_path
        new_id = new.id
        assert len(videos) == 2
        assert not Path(videos[-1].stored_path).is_absolute()

    payload = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    assert payload["source"] == "video-extraction"
    assert payload["interval"] == 2.0
    assert payload["frames"] == [{"id": "frame-old", "video_id": "video-old"}]
    assert payload["appended_videos"][0]["original_name"] == "new.mp4"
    sync_selection("batch-existing", manifest.parent, registry, storage_root=storage, changes={new_id: "rejected/duplicate"})
    with session_scope(registry) as session:
        moved = session.get(FrameAsset, new_id)
        assert moved.storage_key == moved.stored_path
        assert "/rejected/duplicate/" in moved.stored_path
        assert (storage / moved.stored_path).is_file()


def test_forwards_frame_extraction_bounds_and_records_them_in_manifest(tmp_path: Path) -> None:
    storage, registry, source, manifest = _arrange(tmp_path)
    calls = []

    def fake_extract(video_path, output_dir, collection_id, video_id, interval, quality, **options):
        calls.append(options)
        output_dir.mkdir(parents=True, exist_ok=True)
        frame_path = output_dir / f"{video_id}.jpg"
        frame_path.write_bytes(b"bounded-frame")
        return [ExtractedFrame(
            path=frame_path,
            sha256=sha256_file(frame_path),
            source_video_sha256=sha256_file(video_path),
            timestamp_ms=10_500,
            frame_index=105,
            width=640,
            height=480,
        )]

    result = append_videos_to_batch(
        "batch-existing", source, storage, registry,
        interval=0.5, quality=92,
        start_seconds=10, end_seconds=40, max_frames=120,
        extractor=fake_extract,
    )

    assert result.created_frame_count == 1
    assert calls == [{"start_seconds": 10, "end_seconds": 40, "max_frames": 120}]
    payload = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    appended = payload["appended_videos"][0]
    assert appended["interval"] == 0.5
    assert appended["start_seconds"] == 10
    assert appended["end_seconds"] == 40
    assert appended["max_frames"] == 120


def test_rejects_end_before_start_before_touching_storage(tmp_path: Path) -> None:
    storage, registry, source, manifest = _arrange(tmp_path)
    original_manifest = manifest.read_bytes()

    with pytest.raises(ValueError, match="end_seconds must be greater than start_seconds"):
        append_videos_to_batch(
            "batch-existing", source, storage, registry,
            interval=1.0, quality=90, start_seconds=20, end_seconds=10,
        )

    assert manifest.read_bytes() == original_manifest
    with session_scope(registry) as session:
        assert session.query(VideoAsset).count() == 1


def test_skips_task_duplicate_video_without_extracting_again(tmp_path: Path) -> None:
    storage, registry, source, _ = _arrange(tmp_path)
    calls = []

    def fake_extract(*args, **options):
        calls.append(args)
        return []

    first = append_videos_to_batch(
        "batch-existing", source, storage, registry,
        interval=1.0, quality=90, extractor=fake_extract,
    )
    second = append_videos_to_batch(
        "batch-existing", source, storage, registry,
        interval=1.0, quality=90, extractor=fake_extract,
    )

    assert first.imported_video_count == 1
    assert second.imported_video_count == 0
    assert second.duplicate_video_count == 1
    assert len(calls) == 1


def test_failed_extraction_leaves_no_video_record_or_managed_file(tmp_path: Path) -> None:
    storage, registry, source, manifest = _arrange(tmp_path)
    original_manifest = manifest.read_bytes()

    def failed_extract(*args, **kwargs):
        raise RuntimeError("decoder failed")

    with pytest.raises(RuntimeError, match="decoder failed"):
        append_videos_to_batch(
            "batch-existing", source, storage, registry,
            interval=1.0, quality=90, extractor=failed_extract,
        )

    with session_scope(registry) as session:
        assert session.query(VideoAsset).count() == 1
        assert session.query(FrameAsset).count() == 1
    assert manifest.read_bytes() == original_manifest
    videos_dir = storage / "raw-videos" / "inspection" / "collection-existing" / "videos"
    assert not videos_dir.exists() or not list(videos_dir.iterdir())


def test_batch_video_upload_runs_append_job_and_cleans_staging(
    tmp_path: Path, monkeypatch,
) -> None:
    storage, _, _, _ = _arrange(tmp_path)
    captured = {}

    def fake_append(batch_id, source_dir, storage_root, registry, **options):
        captured.update({
            "batch_id": batch_id,
            "filenames": sorted(path.name for path in source_dir.iterdir()),
            "storage_root": storage_root,
            **options,
        })
        assert source_dir.is_dir()
        return VideoAppendResult(batch_id, 1, 0, 3, 0)

    monkeypatch.setattr(app_module, "append_videos_to_batch", fake_append)
    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        response = client.post(
            "/api/frame-batches/batch-existing/videos",
            data={
                "interval": "1.5", "quality": "88",
                "start_seconds": "5", "end_seconds": "90", "max_frames": "240",
            },
            files=[("files", ("new.mp4", b"video", "video/mp4"))],
        )
        assert response.status_code == 202, response.text
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            job = client.get(f"/api/jobs/{response.json()['job_id']}").json()
            if job["status"] in {"completed", "failed"}:
                break
            time.sleep(0.02)

    assert job["status"] == "completed", job
    assert job["payload"] == {
        "batch_id": "batch-existing",
        "imported_video_count": 1,
        "duplicate_video_count": 0,
        "created_frame_count": 3,
        "duplicate_frame_count": 0,
    }
    assert captured["batch_id"] == "batch-existing"
    assert captured["filenames"] == ["new.mp4"]
    assert captured["storage_root"] == storage.resolve()
    assert captured["interval"] == 1.5
    assert captured["quality"] == 88
    assert captured["start_seconds"] == 5
    assert captured["end_seconds"] == 90
    assert captured["max_frames"] == 240
    staging = storage / "imports" / "video-uploads"
    assert not staging.exists() or not list(staging.iterdir())


def test_batch_video_upload_rejects_frame_bounds_that_end_before_they_start(
    tmp_path: Path, monkeypatch,
) -> None:
    storage, _, _, _ = _arrange(tmp_path)
    calls = []
    monkeypatch.setattr(app_module, "append_videos_to_batch", lambda *args, **kwargs: calls.append(kwargs))

    with TestClient(create_app(storage_root=storage, training_engine="simulation")) as client:
        response = client.post(
            "/api/frame-batches/batch-existing/videos",
            data={"interval": "1", "quality": "90", "start_seconds": "30", "end_seconds": "10"},
            files=[("files", ("new.mp4", b"video", "video/mp4"))],
        )

    assert response.status_code == 422, response.text
    assert response.json()["detail"] == "end_seconds must be greater than start_seconds"
    assert calls == []
    staging = storage / "imports" / "video-uploads"
    assert not staging.exists() or not list(staging.iterdir())
