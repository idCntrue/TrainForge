import json
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from yolo_factory.annotations.exporter import export_reviewed_annotations
from yolo_factory.annotations.repository import AnnotationRepository
from yolo_factory.common.path_safety import UnsafePathError
from yolo_factory.registry.database import create_registry, session_scope
from yolo_factory.common.hashing import sha256_file
from yolo_factory.registry.models import AnnotationExport, FrameAsset, FrameBatch, Task, VideoAsset, VideoCollection


def test_exports_reviewed_segment_annotations_as_deterministic_yolo(tmp_path: Path) -> None:
    storage = tmp_path / "storage"
    image_path = storage / "frames" / "selected" / "frame.jpg"
    image_path.parent.mkdir(parents=True)
    Image.new("RGB", (100, 80), "white").save(image_path)
    registry = create_registry(storage / "registry" / "factory.db")
    with session_scope(registry) as session:
        session.add(Task(id="inspection", task_type="segment", annotation_format="yolo-seg", classes_json=json.dumps(["door"])))
    with session_scope(registry) as session:
        session.add(VideoCollection(id="collection", task_id="inspection"))
    with session_scope(registry) as session:
        session.add(VideoAsset(id="video", collection_id="collection", original_name="video.mp4", stored_path="raw/video.mp4", sha256="a" * 64, size_bytes=1))
        session.add(FrameBatch(id="batch", collection_id="collection", manifest_path="frames/manifest.yaml"))
    with session_scope(registry) as session:
        session.add(FrameAsset(id="frame", batch_id="batch", video_id="video", stored_path=str(image_path), sha256="b" * 64, timestamp_ms=0, frame_index=0, status="selected"))
    repository = AnnotationRepository(registry)
    repository.sync_selected_frames("inspection")
    _, annotated = repository.create_shape("frame", revision=0, class_id=0, class_name="door", shape_type="polygon", coordinates=[0.1, 0.1, 0.9, 0.1, 0.5, 0.9], source="manual")
    repository.set_status("frame", revision=annotated.revision, status="reviewed")

    result = export_reviewed_annotations("inspection", "native-1", storage, registry)

    label = result.extracted_root / "train" / "labels" / "frame.txt"
    assert label.read_text(encoding="utf-8") == "0 0.100000 0.100000 0.900000 0.100000 0.500000 0.900000\n"
    assert (result.extracted_root / "train" / "images" / "frame.jpg").is_file()
    assert result.sample_count == 1
    source_index = json.loads((result.extracted_root / "source-index.json").read_text(encoding="utf-8"))
    assert source_index[0]["image_sha256"] == sha256_file(image_path)
    assert source_index[0]["label_sha256"] == sha256_file(label)
    archive = result.extracted_root.parent / "original.zip"
    with zipfile.ZipFile(archive) as bundle:
        assert set(bundle.namelist()) >= {
            "data.yaml",
            "classes.txt",
            "source-index.json",
            "train/images/frame.jpg",
            "train/labels/frame.txt",
        }
    with session_scope(registry) as session:
        record = session.get(AnnotationExport, result.export_id)
        assert record.sha256 == sha256_file(archive)

    with pytest.raises(ValueError, match="already exists"):
        export_reviewed_annotations("inspection", "native-1", storage, registry)


def test_exports_reviewed_empty_annotation_as_negative_sample(tmp_path: Path) -> None:
    storage = tmp_path / "storage"
    image_path = storage / "frames" / "negative.jpg"
    image_path.parent.mkdir(parents=True)
    Image.new("RGB", (32, 32), "black").save(image_path)
    registry = create_registry(storage / "registry" / "factory.db")
    with session_scope(registry) as session:
        session.add(Task(id="inspection", task_type="detect", annotation_format="yolo-detect", classes_json='["door"]'))
        session.add(VideoCollection(id="collection", task_id="inspection"))
    with session_scope(registry) as session:
        session.add(VideoAsset(id="video", collection_id="collection", original_name="v.mp4", stored_path="v.mp4", sha256="a" * 64, size_bytes=1))
        session.add(FrameBatch(id="batch", collection_id="collection", manifest_path="manifest.yaml"))
    with session_scope(registry) as session:
        session.add(FrameAsset(id="negative", batch_id="batch", video_id="video", stored_path=str(image_path), sha256="b" * 64, timestamp_ms=0, frame_index=0, status="selected"))
    repository = AnnotationRepository(registry)
    repository.sync_selected_frames("inspection")
    reviewed = repository.set_status("negative", revision=0, status="reviewed")

    result = export_reviewed_annotations("inspection", "negative-1", storage, registry)

    assert reviewed.status == "reviewed"
    assert (result.extracted_root / "train" / "labels" / "negative.txt").read_bytes() == b""


def test_skips_pixel_identical_duplicates_so_splits_cannot_leak(tmp_path: Path) -> None:
    storage = tmp_path / "storage"
    first_path = storage / "frames" / "a.jpg"
    second_path = storage / "frames" / "a (1).jpg"
    first_path.parent.mkdir(parents=True)
    Image.new("RGB", (48, 40), "white").save(first_path)
    second_path.write_bytes(first_path.read_bytes())
    registry = create_registry(storage / "registry" / "factory.db")
    with session_scope(registry) as session:
        session.add(Task(id="inspection", task_type="detect", annotation_format="yolo-detect", classes_json='["door"]'))
        session.add(VideoCollection(id="collection", task_id="inspection"))
    with session_scope(registry) as session:
        session.add(VideoAsset(id="video-1", collection_id="collection", original_name="1.mp4", stored_path="1.mp4", sha256="a" * 64, size_bytes=1))
        session.add(VideoAsset(id="video-2", collection_id="collection", original_name="2.mp4", stored_path="2.mp4", sha256="b" * 64, size_bytes=1))
        session.add(FrameBatch(id="batch", collection_id="collection", manifest_path="manifest.yaml"))
    with session_scope(registry) as session:
        session.add(FrameAsset(id="frame-a", batch_id="batch", video_id="video-1", stored_path=str(first_path), sha256="c" * 64, timestamp_ms=0, frame_index=0, status="selected"))
        session.add(FrameAsset(id="frame-b", batch_id="batch", video_id="video-2", stored_path=str(second_path), sha256="d" * 64, timestamp_ms=0, frame_index=0, status="selected"))
    repository = AnnotationRepository(registry)
    repository.sync_selected_frames("inspection")
    for frame_id in ("frame-a", "frame-b"):
        _, annotated = repository.create_shape(frame_id, revision=0, class_id=0, class_name="door", shape_type="box", coordinates=[0.5, 0.5, 0.4, 0.4], source="manual")
        repository.set_status(frame_id, revision=annotated.revision, status="reviewed")

    result = export_reviewed_annotations("inspection", "dedupe-1", storage, registry)

    assert result.sample_count == 1
    assert result.duplicate_samples_skipped == 1
    images = sorted(path.name for path in (result.extracted_root / "train" / "images").iterdir())
    assert images == ["a.jpg"]
    skipped = json.loads((result.extracted_root / "skipped-duplicates.json").read_text(encoding="utf-8"))
    assert skipped == [{"frame_id": "frame-b", "duplicate_of": "frame-a"}]
    source_index = json.loads((result.extracted_root / "source-index.json").read_text(encoding="utf-8"))
    assert [entry["frame_id"] for entry in source_index] == ["frame-a"]


def test_rejects_export_name_that_escapes_storage_root(tmp_path: Path) -> None:
    storage = tmp_path / "storage"
    image_path = storage / "frames" / "frame.jpg"
    image_path.parent.mkdir(parents=True)
    Image.new("RGB", (32, 32), "white").save(image_path)
    registry = create_registry(storage / "registry" / "factory.db")
    with session_scope(registry) as session:
        session.add(Task(id="inspection", task_type="detect", annotation_format="yolo-detect", classes_json='["door"]'))
        session.add(VideoCollection(id="collection", task_id="inspection"))
    with session_scope(registry) as session:
        session.add(VideoAsset(id="video", collection_id="collection", original_name="v.mp4", stored_path="v.mp4", sha256="a" * 64, size_bytes=1))
        session.add(FrameBatch(id="batch", collection_id="collection", manifest_path="manifest.yaml"))
    with session_scope(registry) as session:
        session.add(FrameAsset(id="frame", batch_id="batch", video_id="video", stored_path=str(image_path), sha256="b" * 64, timestamp_ms=0, frame_index=0, status="selected"))
    repository = AnnotationRepository(registry)
    repository.sync_selected_frames("inspection")
    repository.set_status("frame", revision=0, status="reviewed")
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "keep.txt").write_text("untouched", encoding="utf-8")

    for export_name in ("../../victim", str(tmp_path / "victim"), "..", "a/b"):
        with pytest.raises(UnsafePathError):
            export_reviewed_annotations("inspection", export_name, storage, registry)

    assert (victim / "keep.txt").read_text(encoding="utf-8") == "untouched"
    assert list(victim.iterdir()) == [victim / "keep.txt"]
    with session_scope(registry) as session:
        assert session.query(AnnotationExport).count() == 0
