from pathlib import Path

import pytest

from yolo_factory.frames.extractor import extract_interval_frames


@pytest.mark.parametrize("interval", [0, -1])
def test_rejects_nonpositive_interval(tmp_path: Path, interval: float) -> None:
    with pytest.raises(ValueError, match="interval"):
        extract_interval_frames(
            video_path=tmp_path / "missing.avi",
            output_dir=tmp_path / "frames",
            collection_id="collection-20260713-001",
            video_id="video-test",
            interval_seconds=interval,
        )


@pytest.mark.parametrize("quality", [0, 101])
def test_rejects_invalid_jpeg_quality(tmp_path: Path, quality: int) -> None:
    with pytest.raises(ValueError, match="quality"):
        extract_interval_frames(
            video_path=tmp_path / "missing.avi",
            output_dir=tmp_path / "frames",
            collection_id="collection-20260713-001",
            video_id="video-test",
            interval_seconds=1,
            jpeg_quality=quality,
        )


def test_rejects_negative_start_seconds(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="start_seconds"):
        extract_interval_frames(
            video_path=tmp_path / "missing.avi",
            output_dir=tmp_path / "frames",
            collection_id="collection-20260713-001",
            video_id="video-test",
            interval_seconds=1,
            start_seconds=-1,
        )


@pytest.mark.parametrize(("start", "end"), [(5, 5), (5, 3)])
def test_rejects_end_not_after_start(tmp_path: Path, start: float, end: float) -> None:
    with pytest.raises(ValueError, match="end_seconds"):
        extract_interval_frames(
            video_path=tmp_path / "missing.avi",
            output_dir=tmp_path / "frames",
            collection_id="collection-20260713-001",
            video_id="video-test",
            interval_seconds=1,
            start_seconds=start,
            end_seconds=end,
        )


@pytest.mark.parametrize("max_frames", [0, -1])
def test_rejects_nonpositive_max_frames(tmp_path: Path, max_frames: int) -> None:
    with pytest.raises(ValueError, match="max_frames"):
        extract_interval_frames(
            video_path=tmp_path / "missing.avi",
            output_dir=tmp_path / "frames",
            collection_id="collection-20260713-001",
            video_id="video-test",
            interval_seconds=1,
            max_frames=max_frames,
        )
