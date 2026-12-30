import json
import hashlib
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from yolo_factory.frames.selection import batch_lock, sync_selection
from yolo_factory.registry.database import create_registry, session_scope
from yolo_factory.registry.models import (
    FrameAsset,
    FrameBatch,
    Task,
    VideoAsset,
    VideoCollection,
)


def _seed_frames(registry, batch_dir: Path) -> None:
    with session_scope(registry) as session:
        session.add(
            Task(
                id="signal-light-detection",
                task_type="detect",
                annotation_format="yolo-detect",
                classes_json=json.dumps(["red"]),
            )
        )

        session.flush()
        session.add(
            VideoCollection(
                id="collection-20260713-001",
                task_id="signal-light-detection",
            )
        )
        session.flush()
        session.add(
            VideoAsset(
                id="video-test",
                collection_id="collection-20260713-001",
                original_name="source.avi",
                stored_path="raw-videos/source.avi",
                sha256="1" * 64,
                size_bytes=10,
            )
        )
        session.flush()
        session.add(
            FrameBatch(
                id="frames-20260713-001",
                collection_id="collection-20260713-001",
                manifest_path=(batch_dir / "manifest.yaml").as_posix(),
            )
        )
        session.flush()
        session.add_all(
            [
                FrameAsset(
                    id="frame-selected",
                    batch_id="frames-20260713-001",
                    video_id="video-test",
                    stored_path=(batch_dir / "candidates" / "selected.jpg").as_posix(),
                    sha256=hashlib.sha256(b"selected").hexdigest(),
                    timestamp_ms=0,
                    frame_index=0,
                ),
                FrameAsset(
                    id="frame-rejected",
                    batch_id="frames-20260713-001",
                    video_id="video-test",
                    stored_path=(batch_dir / "candidates" / "rejected.jpg").as_posix(),
                    sha256=hashlib.sha256(b"rejected").hexdigest(),
                    timestamp_ms=500,
                    frame_index=5,
                ),
            ]
        )


def test_syncs_selected_and_rejected_folders(tmp_path: Path) -> None:
    batch_dir = tmp_path / "frames-20260713-001"
    selected = batch_dir / "selected"
    rejected = batch_dir / "rejected" / "blur"
    selected.mkdir(parents=True)
    rejected.mkdir(parents=True)
    (selected / "selected.jpg").write_bytes(b"selected")
    (rejected / "rejected.jpg").write_bytes(b"rejected")
    registry = create_registry(tmp_path / "registry.db")
    _seed_frames(registry, batch_dir)

    summary = sync_selection(
        batch_id="frames-20260713-001",
        batch_dir=batch_dir,
        registry=registry,
    )

    assert summary.selected == 1
    assert summary.rejected == 1
    with session_scope(registry) as session:
        selected_frame = session.get(FrameAsset, "frame-selected")
        rejected_frame = session.get(FrameAsset, "frame-rejected")
        assert selected_frame.status == "selected"
        assert selected_frame.rejection_reason is None
        assert rejected_frame.status == "rejected"
        assert rejected_frame.rejection_reason == "blur"
    manifest = yaml.safe_load(
        (batch_dir / "selection-manifest.yaml").read_text(encoding="utf-8")
    )
    assert [item["id"] for item in manifest["frames"]] == [
        "frame-rejected",
        "frame-selected",
    ]


def test_ignores_unregistered_file(tmp_path: Path) -> None:
    batch_dir = tmp_path / "frames-20260713-001"
    selected = batch_dir / "selected"
    selected.mkdir(parents=True)
    (selected / "unknown.jpg").write_bytes(b"unknown")
    registry = create_registry(tmp_path / "registry.db")
    _seed_frames(registry, batch_dir)

    result = sync_selection(batch_id="frames-20260713-001", batch_dir=batch_dir, registry=registry)
    assert result.orphan_count == 1
    assert (selected / "unknown.jpg").is_file()


def test_repairs_wrong_location_and_keeps_relative_paths(tmp_path: Path) -> None:
    batch_dir = tmp_path / "frame-batches/task/frames-20260713-001"
    rejected = batch_dir / "rejected" / "duplicate"
    rejected.mkdir(parents=True)
    (rejected / "selected.jpg").write_bytes(b"selected")
    (rejected / "orphan.jpg").write_bytes(b"orphan")
    registry = create_registry(tmp_path / "registry.db")
    _seed_frames(registry, batch_dir)
    summary = sync_selection("frames-20260713-001", batch_dir, registry, storage_root=tmp_path)
    with session_scope(registry) as session:
        frame = session.get(FrameAsset, "frame-selected")
        assert frame.stored_path == "frame-batches/task/frames-20260713-001/rejected/duplicate/selected.jpg"
        assert frame.storage_key == frame.stored_path
        assert frame.status == "rejected" and frame.rejection_reason == "duplicate"
    assert summary.orphan_count == 1


def test_selection_rolls_back_moves_and_database_when_manifest_fails(tmp_path: Path, monkeypatch) -> None:
    batch_dir = tmp_path / "frame-batches/task/frames-20260713-001"
    source = batch_dir / "candidates" / "selected.jpg"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"selected")
    registry = create_registry(tmp_path / "registry.db")
    _seed_frames(registry, batch_dir)
    def fail(*args, **kwargs):
        raise OSError("manifest failure")
    monkeypatch.setattr("yolo_factory.frames.selection.write_manifest", fail)
    with pytest.raises(OSError, match="manifest failure"):
        sync_selection("frames-20260713-001", batch_dir, registry, storage_root=tmp_path, filenames={"selected.jpg": "rejected/duplicate"})
    assert source.is_file()
    assert not (batch_dir / "rejected/duplicate/selected.jpg").exists()
    with session_scope(registry) as session:
        assert session.get(FrameAsset, "frame-selected").stored_path == source.as_posix()


def test_repeated_and_concurrent_selection_is_idempotent(tmp_path: Path) -> None:
    batch_dir = tmp_path / "frame-batches/task/frames-20260713-001"
    source = batch_dir / "candidates" / "selected.jpg"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"selected")
    registry = create_registry(tmp_path / "registry.db")
    _seed_frames(registry, batch_dir)
    def save():
        return sync_selection("frames-20260713-001", batch_dir, registry, storage_root=tmp_path, changes={"frame-selected": "selected"})
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: save(), range(2)))
    assert all(result.selected == 1 for result in results)
    assert (batch_dir / "selected/selected.jpg").read_bytes() == b"selected"
    with session_scope(registry) as session:
        frame = session.get(FrameAsset, "frame-selected")
        assert frame.storage_key == frame.stored_path == "frame-batches/task/frames-20260713-001/selected/selected.jpg"


def test_rejects_ambiguous_filename_without_moving_anything(tmp_path: Path) -> None:
    batch_dir = tmp_path / "frame-batches/task/frames-20260713-001"
    candidate = batch_dir / "candidates/selected.jpg"
    selected = batch_dir / "selected/selected.jpg"
    candidate.parent.mkdir(parents=True)
    selected.parent.mkdir(parents=True)
    candidate.write_bytes(b"candidate")
    selected.write_bytes(b"selected")
    registry = create_registry(tmp_path / "registry.db")
    _seed_frames(registry, batch_dir)
    with pytest.raises(ValueError, match="ambiguous"):
        sync_selection("frames-20260713-001", batch_dir, registry, storage_root=tmp_path, changes={"frame-selected": "selected"})
    assert candidate.read_bytes() == b"candidate"
    assert selected.read_bytes() == b"selected"


def test_batch_lock_is_shared_across_processes(tmp_path: Path) -> None:
    command = [sys.executable, "-c", "import sys; from pathlib import Path; from yolo_factory.frames.selection import batch_lock; print(batch_lock(Path(sys.argv[1]), 'batch').acquire(blocking=False))", str(tmp_path)]
    with batch_lock(tmp_path, "batch"):
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        assert result.stdout.strip() == "False"


def test_sync_ignores_trashed_registered_frames(tmp_path: Path) -> None:
    batch_dir = tmp_path / "frames-20260713-001"
    selected = batch_dir / "selected"
    selected.mkdir(parents=True)
    (selected / "selected.jpg").write_bytes(b"selected")
    registry = create_registry(tmp_path / "registry.db")
    _seed_frames(registry, batch_dir)
    with session_scope(registry) as session:
        frame = session.get(FrameAsset, "frame-selected")
        frame.lifecycle_status = "trashed"

    summary = sync_selection("frames-20260713-001", batch_dir, registry)

    assert summary.selected == 0
    manifest = yaml.safe_load((batch_dir / "selection-manifest.yaml").read_text(encoding="utf-8"))
    assert "frame-selected" not in [item["id"] for item in manifest["frames"]]


@pytest.mark.parametrize("expected", [hashlib.sha256(b"original").hexdigest(), "", "invalid"])
def test_reconcile_rejects_same_name_wrong_or_unknown_hash(tmp_path: Path, expected: str) -> None:
    batch = tmp_path / "frame-batches/task/frames-20260713-001"
    candidate = batch / "rejected/duplicate/selected.jpg"
    candidate.parent.mkdir(parents=True)
    candidate.write_bytes(b"other")
    registry = create_registry(tmp_path / "registry.db")
    _seed_frames(registry, batch)
    with session_scope(registry) as session:
        frame = session.get(FrameAsset, "frame-selected")
        frame.sha256 = expected
        old_path = frame.stored_path
    summary = sync_selection("frames-20260713-001", batch, registry, storage_root=tmp_path)
    with session_scope(registry) as session:
        assert session.get(FrameAsset, "frame-selected").stored_path == old_path
    assert summary.orphan_count == 1
