import json
from pathlib import Path

from fastapi.testclient import TestClient

from yolo_factory.api.app import create_app
from yolo_factory.registry.database import create_registry, session_scope
from yolo_factory.registry.models import (
    AnnotationImageRecord,
    FrameAsset,
    FrameBatch,
    Task,
    VideoAsset,
    VideoCollection,
)


def _seed(registry) -> None:
    with session_scope(registry) as session:
        session.add(Task(
            id="inspection",
            task_type="segment",
            annotation_format="yolo-seg",
            classes_json=json.dumps(["defect"]),
        ))
    with session_scope(registry) as session:
        session.add(VideoCollection(id="videos-0714", task_id="inspection"))
    with session_scope(registry) as session:
        session.add(VideoAsset(
            id="video-1",
            collection_id="videos-0714",
            original_name="LINE-A.mp4",
            stored_path="raw-videos/inspection/LINE-A.mp4",
            sha256="a" * 64,
            size_bytes=1000,
        ))
        session.add(VideoAsset(
            id="video-2",
            collection_id="videos-0714",
            original_name="LINE-B.MOV",
            stored_path="raw-videos/inspection/LINE-B.MOV",
            sha256="b" * 64,
            size_bytes=2000,
        ))
    with session_scope(registry) as session:
        session.add(FrameBatch(id="frames-1", collection_id="videos-0714", manifest_path="frames/1.json"))
    with session_scope(registry) as session:
        session.add_all([
            FrameAsset(id="f-1", batch_id="frames-1", video_id="video-1", stored_path="frames/1.jpg", sha256="c" * 64, timestamp_ms=0, frame_index=0, status="selected"),
            FrameAsset(id="f-2", batch_id="frames-1", video_id="video-1", stored_path="frames/2.jpg", sha256="d" * 64, timestamp_ms=1000, frame_index=1, status="rejected"),
            FrameAsset(id="f-3", batch_id="frames-1", video_id="video-2", stored_path="frames/3.jpg", sha256="e" * 64, timestamp_ms=0, frame_index=2, status="candidate"),
            FrameAsset(id="f-4", batch_id="frames-1", video_id="video-2", stored_path="frames/4.jpg", sha256="f" * 64, timestamp_ms=1000, frame_index=3, status="selected", lifecycle_status="trashed"),
        ])
    # 图片导入批次：素材是图片，一个抽帧批次里全是被选中的帧。
    with session_scope(registry) as session:
        session.add(VideoCollection(id="images-1008", task_id="inspection"))
    with session_scope(registry) as session:
        session.add(VideoAsset(
            id="image-1",
            collection_id="images-1008",
            original_name="IMG_001.jpg",
            stored_path="frame-batches/inspection/images-1008/IMG_001.jpg",
            sha256="1" * 64,
            size_bytes=300,
        ))
        session.add(VideoAsset(
            id="image-2",
            collection_id="images-1008",
            original_name="IMG_002.png",
            stored_path="frame-batches/inspection/images-1008/IMG_002.png",
            sha256="2" * 64,
            size_bytes=400,
        ))
    with session_scope(registry) as session:
        session.add(FrameBatch(id="images-1008", collection_id="images-1008", manifest_path="frames/2.json"))
    with session_scope(registry) as session:
        session.add_all([
            FrameAsset(id="i-1", batch_id="images-1008", video_id="image-1", stored_path="frames/i1.jpg", sha256="3" * 64, timestamp_ms=0, frame_index=0, status="selected"),
            FrameAsset(id="i-2", batch_id="images-1008", video_id="image-2", stored_path="frames/i2.jpg", sha256="4" * 64, timestamp_ms=0, frame_index=1, status="selected"),
        ])
    # 标注记录：i-1 已审核，f-1 标注过但还没审核。
    with session_scope(registry) as session:
        session.add_all([
            AnnotationImageRecord(
                frame_id="i-1",
                task_id="inspection",
                image_path="frames/i1.jpg",
                width=640,
                height=480,
                status="reviewed",
            ),
            AnnotationImageRecord(
                frame_id="f-1",
                task_id="inspection",
                image_path="frames/1.jpg",
                width=640,
                height=480,
                status="annotated",
            ),
        ])
    # 空批次：建了但还没有上传任何素材。
    with session_scope(registry) as session:
        session.add(VideoCollection(id="empty-1120", task_id="inspection"))


def _client(tmp_path: Path) -> TestClient:
    storage = tmp_path / "storage"
    registry = create_registry(storage / "registry" / "factory.db")
    _seed(registry)
    return TestClient(create_app(storage_root=storage))


def test_collection_overview_splits_assets_and_rolls_up_frames(tmp_path: Path) -> None:
    client = _client(tmp_path)
    response = client.get("/api/video-collections/overview")
    assert response.status_code == 200
    batches = {item["id"]: item for item in response.json()}

    videos = batches["videos-0714"]
    assert videos["asset_count"] == 2
    assert videos["video_count"] == 2
    assert videos["image_count"] == 0
    assert videos["total_size_bytes"] == 3000
    assert videos["frame_batches"] == 1
    assert videos["latest_batch_id"] == "frames-1"
    # 回收站里的帧不参与统计。
    assert videos["frame_total"] == 3
    assert videos["frame_selected"] == 1
    assert videos["frame_rejected"] == 1
    assert videos["frame_candidate"] == 1

    images = batches["images-1008"]
    assert images["asset_count"] == 2
    assert images["video_count"] == 0
    assert images["image_count"] == 2
    assert images["frame_total"] == 2
    assert images["frame_selected"] == 2
    assert images["frame_candidate"] == 0
    assert images["annotation_total"] == 1
    assert images["annotation_reviewed"] == 1
    # 选中帧优先作为封面；图片批次里是 i-1。
    assert images["preview_frame_id"] == "i-1"
    assert images["asset_names"] == ["IMG_001.jpg", "IMG_002.png"]

    assert videos["annotation_annotated"] == 1
    assert videos["annotation_reviewed"] == 0
    assert videos["preview_frame_id"] == "f-1"


def test_collection_contents_pages_assets_and_lists_batches(tmp_path: Path) -> None:
    client = _client(tmp_path)
    response = client.get("/api/video-collections/images-1008/contents?asset_page=1&asset_page_size=1")
    assert response.status_code == 200
    payload = response.json()

    assert payload["asset_total"] == 2
    assert payload["asset_page"] == 1
    assert len(payload["assets"]) == 1
    asset = payload["assets"][0]
    assert asset["original_name"] == "IMG_001.jpg"
    assert asset["kind"] == "image"
    # 图片素材本身就是一帧，直接拿它做缩略图。
    assert asset["preview_frame_id"] == "i-1"

    assert [batch["id"] for batch in payload["batches"]] == ["images-1008"]
    assert payload["batches"][0]["frame_total"] == 2
    assert payload["batches"][0]["frame_selected"] == 2
    assert payload["preview_frame_ids"] == ["i-1", "i-2"]


def test_collection_contents_rejects_unknown_collection(tmp_path: Path) -> None:
    client = _client(tmp_path)
    assert client.get("/api/video-collections/missing/contents").status_code == 404


def test_frame_thumbnail_is_generated_and_cached(tmp_path: Path) -> None:
    storage = tmp_path / "storage"
    registry = create_registry(storage / "registry" / "factory.db")
    _seed(registry)
    image_path = storage / "frames" / "i1.jpg"
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(_jpeg_bytes())

    client = TestClient(create_app(storage_root=storage))
    first = client.get("/api/frame-assets/i-1/thumbnail")
    assert first.status_code == 200
    assert first.headers["content-type"] == "image/jpeg"
    cached = storage / "thumbnails" / "frames"
    assert len(list(cached.glob("*.jpg"))) == 1

    assert client.get("/api/frame-assets/missing/thumbnail").status_code == 404


def _jpeg_bytes() -> bytes:
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), (30, 120, 90)).save(buffer, format="JPEG")
    return buffer.getvalue()


def test_collection_overview_reports_empty_collection_without_batches(tmp_path: Path) -> None:
    client = _client(tmp_path)
    batches = {item["id"]: item for item in client.get("/api/video-collections/overview").json()}

    empty = batches["empty-1120"]
    assert empty["asset_count"] == 0
    assert empty["frame_batches"] == 0
    assert empty["latest_batch_id"] is None
    assert empty["frame_total"] == 0
