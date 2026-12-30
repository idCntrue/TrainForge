from datetime import datetime, timedelta, timezone
import hashlib
from pathlib import Path

import pytest
import yaml

from yolo_factory.frames.recycle_bin import FrameRecycleBin
from yolo_factory.registry.database import create_registry, session_scope
from yolo_factory.registry.models import (
    AnnotationImageRecord, AnnotationShapeRecord, FrameAsset, FrameBatch,
    Task, VideoAsset, VideoCollection,
)
from yolo_factory.storage.objects import LocalObjectStorage


def _recycle_bin(tmp_path: Path) -> tuple[FrameRecycleBin, object]:
    registry = create_registry(tmp_path / "registry" / "factory.db")
    image = tmp_path / "frame-batches" / "task" / "batch" / "selected" / "one.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"image")
    with session_scope(registry) as session:
        session.add(Task(id="task", task_type="detect", annotation_format="yolo-detect", classes_json='["sign"]'))
        session.add(VideoCollection(id="collection", task_id="task"))
    with session_scope(registry) as session:
        session.add(VideoAsset(id="video", collection_id="collection", original_name="one.jpg", stored_path=image.relative_to(tmp_path).as_posix(), sha256="a" * 64, size_bytes=5))
        session.add(FrameBatch(id="batch", collection_id="collection", manifest_path="manifest.json"))
    with session_scope(registry) as session:
        session.add(FrameAsset(id="frame", batch_id="batch", video_id="video", stored_path=image.relative_to(tmp_path).as_posix(), sha256="a" * 64, timestamp_ms=0, frame_index=0, status="selected", storage_key=image.relative_to(tmp_path).as_posix(), size_bytes=5))
    with session_scope(registry) as session:
        session.add(AnnotationImageRecord(frame_id="frame", task_id="task", image_path=image.relative_to(tmp_path).as_posix(), width=10, height=10, status="reviewed", revision=1))
    with session_scope(registry) as session:
        session.add(AnnotationShapeRecord(id="shape", frame_id="frame", class_id=0, class_name="sign", shape_type="box", coordinates_json="[0,0,1,1]", source="manual"))
    return FrameRecycleBin(registry, LocalObjectStorage(tmp_path), operations_root=tmp_path / "recycle-bin/operations"), registry


def test_trash_and_restore_preserve_annotations_and_previous_status(tmp_path: Path) -> None:
    recycle, registry = _recycle_bin(tmp_path)
    recycle.trash(["frame"])
    manifest_path = tmp_path / "frame-batches/task/batch/selection-manifest.yaml"
    assert yaml.safe_load(manifest_path.read_text(encoding="utf-8"))["frames"] == []
    with session_scope(registry) as session:
        frame = session.get(FrameAsset, "frame")
        assert frame.lifecycle_status == "trashed"
        assert frame.pre_trash_status == "selected"
        assert session.get(AnnotationImageRecord, "frame") is not None

    recycle.restore(["frame"])
    assert yaml.safe_load(manifest_path.read_text(encoding="utf-8"))["frames"][0]["id"] == "frame"
    with session_scope(registry) as session:
        frame = session.get(FrameAsset, "frame")
        assert frame.lifecycle_status == "active"
        assert frame.status == "selected"
        assert session.get(AnnotationShapeRecord, "shape") is not None


def test_permanent_purge_deletes_file_frame_source_and_annotations(tmp_path: Path) -> None:
    recycle, registry = _recycle_bin(tmp_path)
    recycle.trash(["frame"])
    result = recycle.purge(["frame"])

    assert result.deleted_count == 1
    assert result.released_bytes == 5
    with session_scope(registry) as session:
        assert session.get(FrameAsset, "frame") is None
        assert session.get(VideoAsset, "video") is None
        assert session.get(AnnotationImageRecord, "frame") is None
        assert session.get(AnnotationShapeRecord, "shape") is None
    assert not (tmp_path / "frame-batches/task/batch/selected/one.jpg").exists()


def test_purge_requires_trashed_frame_and_expiry_respects_boundary(tmp_path: Path) -> None:
    recycle, registry = _recycle_bin(tmp_path)
    with pytest.raises(ValueError, match="recycle bin"):
        recycle.purge(["frame"])
    recycle.trash(["frame"])
    with session_scope(registry) as session:
        session.get(FrameAsset, "frame").purge_after = datetime.now(timezone.utc) + timedelta(days=1)
    assert recycle.purge_expired().deleted_count == 0
    with session_scope(registry) as session:
        session.get(FrameAsset, "frame").purge_after = datetime.now(timezone.utc) - timedelta(seconds=1)
    assert recycle.purge_expired().deleted_count == 1


def test_purge_accepts_legacy_absolute_paths_inside_storage_root(tmp_path: Path) -> None:
    recycle, registry = _recycle_bin(tmp_path)
    image = tmp_path / "frame-batches/task/batch/selected/one.jpg"
    with session_scope(registry) as session:
        frame = session.get(FrameAsset, "frame")
        frame.storage_key = image.resolve().as_posix()
        frame.stored_path = image.resolve().as_posix()

    recycle.trash(["frame"])
    result = recycle.purge(["frame"])

    assert result.failed_keys == ()
    assert not image.exists()


def test_purge_prefers_current_path_over_stale_storage_key(tmp_path: Path) -> None:
    recycle, registry = _recycle_bin(tmp_path)
    image = tmp_path / "frame-batches/task/batch/selected/one.jpg"
    with session_scope(registry) as session:
        frame = session.get(FrameAsset, "frame")
        frame.storage_key = "frame-batches/task/batch/candidates/one.jpg"
        frame.stored_path = image.resolve().as_posix()
    recycle.trash(["frame"])
    result = recycle.purge(["frame"])
    assert result.failed_keys == ()
    assert result.deleted_count == 1
    assert not image.exists()


def test_purge_reports_deletion_failure_and_preserves_record(tmp_path: Path, monkeypatch) -> None:
    recycle, registry = _recycle_bin(tmp_path)
    recycle.trash(["frame"])
    monkeypatch.setattr("yolo_factory.frames.recycle_bin.os.replace", lambda *args: (_ for _ in ()).throw(OSError("locked")))
    result = recycle.purge(["frame"])
    assert result.deleted_count == 0
    assert result.failed_keys
    with session_scope(registry) as session:
        assert session.get(FrameAsset, "frame") is not None


def test_purge_rejects_same_name_with_different_content(tmp_path: Path) -> None:
    recycle, registry = _recycle_bin(tmp_path)
    recycle.trash(["frame"])
    original = tmp_path / "frame-batches/task/batch/selected/one.jpg"
    original.unlink()
    other = tmp_path / "frame-batches/task/batch/rejected/duplicate/one.jpg"
    other.parent.mkdir(parents=True)
    other.write_bytes(b"different")
    result = recycle.purge(["frame"])
    assert result.deleted_count == 0
    assert result.failed_keys
    assert other.read_bytes() == b"different"
    with session_scope(registry) as session:
        assert session.get(FrameAsset, "frame") is not None


def test_purge_missing_file_does_not_abort_other_rows(tmp_path: Path) -> None:
    recycle, registry = _recycle_bin(tmp_path)
    recycle.trash(["frame"])
    with session_scope(registry) as session:
        session.add(FrameAsset(id="missing", batch_id="batch", video_id="video",
            stored_path="frame-batches/task/batch/selected/missing.jpg",
            storage_key="frame-batches/task/batch/selected/missing.jpg",
            sha256=hashlib.sha256(b"missing").hexdigest(), timestamp_ms=1,
            frame_index=1, status="selected", lifecycle_status="trashed"))
    result = recycle.purge(["frame", "missing"])
    assert result.deleted_count == 1
    assert len(result.failed_keys) == 1
    with session_scope(registry) as session:
        assert session.get(FrameAsset, "frame") is None
        assert session.get(FrameAsset, "missing") is not None


def test_purge_restores_file_when_database_commit_fails(tmp_path: Path, monkeypatch) -> None:
    from sqlalchemy.orm import Session
    recycle, registry = _recycle_bin(tmp_path)
    recycle.trash(["frame"])
    image = tmp_path / "frame-batches/task/batch/selected/one.jpg"
    original_commit = Session.commit
    def fail_commit(session):
        if not image.exists():
            raise OSError("commit failed")
        return original_commit(session)
    monkeypatch.setattr(Session, "commit", fail_commit)
    with pytest.raises(OSError, match="commit failed"):
        recycle.purge(["frame"])
    assert image.read_bytes() == b"image"
    with session_scope(registry) as session:
        assert session.get(FrameAsset, "frame") is not None


def test_purge_restores_when_move_reports_error_after_rename(tmp_path: Path, monkeypatch) -> None:
    import os
    recycle, registry = _recycle_bin(tmp_path)
    recycle.trash(["frame"])
    image = tmp_path / "frame-batches/task/batch/selected/one.jpg"
    replace = os.replace
    def interrupted(source, destination):
        replace(source, destination)
        if Path(source) == image:
            raise OSError("rename reported failure")
    monkeypatch.setattr("yolo_factory.frames.recycle_bin.os.replace", interrupted)
    result = recycle.purge(["frame"])
    assert result.deleted_count == 0
    assert result.failed_keys
    assert image.read_bytes() == b"image"
    with session_scope(registry) as session:
        assert session.get(FrameAsset, "frame") is not None


def test_rejected_purge_restores_file_if_commit_fails(tmp_path: Path, monkeypatch) -> None:
    from sqlalchemy.orm import Session
    recycle, registry = _recycle_bin(tmp_path)
    image = tmp_path / "frame-batches/task/batch/selected/one.jpg"
    with session_scope(registry) as session:
        session.execute(AnnotationShapeRecord.__table__.delete())
        session.execute(AnnotationImageRecord.__table__.delete())
        session.get(FrameAsset, "frame").status = "rejected"
    original_commit = Session.commit
    def fail_commit(session):
        if not image.exists():
            raise OSError("commit failed")
        return original_commit(session)
    monkeypatch.setattr(Session, "commit", fail_commit)
    with pytest.raises(OSError, match="commit failed"):
        recycle.purge_rejected("batch", confirm_count=1)
    assert image.read_bytes() == b"image"
    with session_scope(registry) as session:
        assert session.get(FrameAsset, "frame") is not None


def test_rejected_purge_missing_file_is_reported_per_item(tmp_path: Path) -> None:
    recycle, registry = _recycle_bin(tmp_path)
    with session_scope(registry) as session:
        session.execute(AnnotationShapeRecord.__table__.delete())
        session.execute(AnnotationImageRecord.__table__.delete())
        session.get(FrameAsset, "frame").status = "rejected"
        session.add(FrameAsset(id="missing", batch_id="batch", video_id="video",
            stored_path="frame-batches/task/batch/rejected/duplicate/missing.jpg",
            storage_key="frame-batches/task/batch/rejected/duplicate/missing.jpg",
            sha256=hashlib.sha256(b"missing").hexdigest(), timestamp_ms=1,
            frame_index=1, status="rejected", lifecycle_status="active"))
    result = recycle.purge_rejected("batch", confirm_count=2)
    assert result.deleted_count == 1
    assert len(result.failed_keys) == 1
    with session_scope(registry) as session:
        assert session.get(FrameAsset, "frame") is None
        assert session.get(FrameAsset, "missing") is not None


def test_purge_preserves_a_file_still_referenced_by_another_frame(tmp_path: Path) -> None:
    recycle, registry = _recycle_bin(tmp_path)
    with session_scope(registry) as session:
        original = session.get(FrameAsset, "frame")
        session.add(FrameAsset(id="other-frame", batch_id=original.batch_id, video_id=original.video_id,
                               stored_path=original.stored_path, storage_key=original.storage_key,
                               sha256="d" * 64, timestamp_ms=1, frame_index=1, status="selected"))
    recycle.trash(["frame"])
    result = recycle.purge(["frame"])
    assert result.deleted_count == 1
    assert result.failed_keys == ()
    assert (tmp_path / "frame-batches/task/batch/selected/one.jpg").is_file()
    with session_scope(registry) as session:
        assert session.get(FrameAsset, "other-frame") is not None


def test_repeated_request_id_returns_the_original_mutation_result(tmp_path: Path) -> None:
    recycle, _ = _recycle_bin(tmp_path)

    assert recycle.trash(["frame"], request_id="trash-request-1") == 1
    assert recycle.trash(["frame"], request_id="trash-request-1") == 1
    first = recycle.purge(["frame"], request_id="purge-request-1")
    repeated = recycle.purge(["frame"], request_id="purge-request-1")

    assert repeated == first

def test_rejected_summary_and_purge_rejected_keeps_annotated_and_selected_frames(tmp_path: Path) -> None:
    registry = create_registry(tmp_path / "registry" / "factory.db")
    batch_dir = tmp_path / "frame-batches" / "task" / "batch"
    rejected = batch_dir / "rejected" / "blur" / "bad.jpg"
    annotated = batch_dir / "rejected" / "blur" / "annotated.jpg"
    kept = batch_dir / "selected" / "keep.jpg"
    rejected.parent.mkdir(parents=True)
    kept.parent.mkdir(parents=True)
    rejected.write_bytes(b"bad-image")
    annotated.write_bytes(b"annotated-image")
    kept.write_bytes(b"good-image")
    raw_video = tmp_path / "raw-videos" / "task" / "video.mp4"
    raw_video.parent.mkdir(parents=True)
    raw_video.write_bytes(b"raw-video")
    with session_scope(registry) as session:
        session.add(Task(id="task", task_type="detect", annotation_format="yolo-detect", classes_json='["sign"]'))
        session.add(VideoCollection(id="collection", task_id="task"))
    with session_scope(registry) as session:
        session.add(VideoAsset(id="video", collection_id="collection", original_name="video.mp4", stored_path=raw_video.relative_to(tmp_path).as_posix(), sha256="b" * 64, size_bytes=9))
        session.add(FrameBatch(id="batch", collection_id="collection", manifest_path=(batch_dir / "manifest.yaml").relative_to(tmp_path).as_posix()))
    with session_scope(registry) as session:
        session.add(FrameAsset(id="bad", batch_id="batch", video_id="video", stored_path=rejected.resolve().as_posix(), sha256="c" * 64, timestamp_ms=0, frame_index=0, status="rejected", rejection_reason="blur", storage_key=rejected.relative_to(tmp_path).as_posix(), size_bytes=9))
        session.add(FrameAsset(id="annotated", batch_id="batch", video_id="video", stored_path=annotated.relative_to(tmp_path).as_posix(), sha256="e" * 64, timestamp_ms=500, frame_index=1, status="rejected", rejection_reason="blur", storage_key=annotated.relative_to(tmp_path).as_posix(), size_bytes=11))
        session.add(FrameAsset(id="keep", batch_id="batch", video_id="video", stored_path=kept.resolve().as_posix(), sha256="d" * 64, timestamp_ms=1000, frame_index=2, status="selected", storage_key=kept.relative_to(tmp_path).as_posix(), size_bytes=10))
    with session_scope(registry) as session:
        session.add(AnnotationImageRecord(frame_id="annotated", task_id="task", image_path=annotated.relative_to(tmp_path).as_posix(), width=10, height=10, status="pending", revision=1))
        session.add(AnnotationShapeRecord(id="shape-annotated", frame_id="annotated", class_id=0, class_name="sign", shape_type="box", coordinates_json="[0,0,1,1]", source="manual"))
    for frame_id, suffix in (("bad", b"bad"), ("annotated", b"annotated")):
        digest = hashlib.sha256(suffix).hexdigest()
        for group in ("frames", "annotations"):
            thumb = tmp_path / "thumbnails" / group / f"{digest}.jpg"
            thumb.parent.mkdir(parents=True, exist_ok=True)
            thumb.write_bytes(b"thumb")
    recycle = FrameRecycleBin(registry, LocalObjectStorage(tmp_path), operations_root=tmp_path / "recycle-bin/operations")

    summary = recycle.rejected_summary("batch")
    assert (summary.count, summary.total_bytes) == (1, 9)
    assert (summary.skipped_annotated_count, summary.skipped_annotated_bytes) == (1, 11)
    with pytest.raises(ValueError, match="confirmation count"):
        recycle.purge_rejected("batch", confirm_count=2)
    assert rejected.exists()
    assert recycle.rejected_summary("batch") == summary

    result = recycle.purge_rejected("batch", confirm_count=1, request_id="purge-rejected-1")
    assert result.deleted_count == 1
    assert result.released_bytes == 9
    assert result.failed_keys == ()
    assert result.skipped_annotated_count == 1
    assert not rejected.exists()
    assert annotated.exists()
    assert kept.exists()
    assert raw_video.exists()
    bad_digest = hashlib.sha256(b"bad").hexdigest()
    annotated_digest = hashlib.sha256(b"annotated").hexdigest()
    assert not (tmp_path / "thumbnails" / "frames" / f"{bad_digest}.jpg").exists()
    assert not (tmp_path / "thumbnails" / "annotations" / f"{bad_digest}.jpg").exists()
    assert (tmp_path / "thumbnails" / "frames" / f"{annotated_digest}.jpg").exists()
    with session_scope(registry) as session:
        assert session.get(FrameAsset, "bad") is None
        assert session.get(FrameAsset, "annotated") is not None
        assert session.get(FrameAsset, "annotated").status == "rejected"
        assert session.get(FrameAsset, "keep") is not None
        assert session.get(VideoAsset, "video") is not None
        assert session.get(AnnotationImageRecord, "annotated") is not None
        assert session.get(AnnotationShapeRecord, "shape-annotated") is not None
    manifest = (batch_dir / "selection-manifest.yaml").read_text(encoding="utf-8")
    assert "bad" not in manifest
    assert "annotated" in manifest
    assert "keep" in manifest
    after = recycle.rejected_summary("batch")
    assert (after.count, after.total_bytes) == (0, 0)
    assert (after.skipped_annotated_count, after.skipped_annotated_bytes) == (1, 11)
    repeated = recycle.purge_rejected("batch", confirm_count=1, request_id="purge-rejected-1")
    assert repeated == result
